import typing

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import BaseAdaptiveTransformer, BaseAdaptiveTransformerUnit, resolve_stream_dim
from ezmsg.baseproc.util.profile import profile_subpub
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from .._optional import missing_extra
from ..util import feature_dim
from .base import ModelInitMixin
from .torch import (
    TorchModelSettings,
    TorchModelState,
    TorchProcessorMixin,
)

try:
    import torch
except ImportError as exc:
    raise missing_extra("torch", __name__) from exc


class RNNSettings(TorchModelSettings):
    model_class: str = "ezmsg.learn.model.rnn.RNNModel"
    """
    Fully qualified class path of the model to be used.
    This should be "ezmsg.learn.model.rnn.RNNModel" for this.
    """
    reset_hidden_on_fit: bool = True
    """
    Whether to reset the hidden state on each fit call.
    If True, the hidden state will be reset to zero after each fit.
    If False, the hidden state will be maintained across fit calls.
    """
    preserve_state_across_windows: bool | typing.Literal["auto"] = "auto"
    """
    Whether to preserve the hidden state across windows.
    If True, the hidden state will be preserved across windows.
    If False, the hidden state will be reset at the start of each window.
    If "auto", preserve if there is no overlap in time windows, otherwise reset.
    """
    batch_train: bool = False
    """
    When True, ``partial_fit`` trains on the whole batch of sequences in one forward/backward pass.
    When False, it trains each sample individually (the default).

    In batch mode the training message may carry, in ``attrs``:

    - ``"data_len"``: the valid length of each input sequence, shape ``(batch,)``. The model then
      runs over packed sequences, so it never sees the padding. Without it, every sequence is
      treated as full length. Padded timesteps still enter non-CTC losses either way: the loss is
      not masked.
    - ``"trigger_len"``: the valid length of each target sequence, shape ``(batch,)``.

    ``torch.nn.CTCLoss`` requires both. Its targets are class indices, padded to ``(batch, S)``.
    """


class RNNState(TorchModelState):
    hx: typing.Optional[torch.Tensor] = None


class RNNProcessor(
    BaseAdaptiveTransformer[RNNSettings, AxisArray, AxisArray, RNNState],
    TorchProcessorMixin,
    ModelInitMixin,
):
    # The mixin follows the base class in the MRO, so its hash must be named here to take effect.
    _hash_message = TorchProcessorMixin._hash_message
    # Windowed (win, time, ch) input accumulates along win; raw (time, ch) along time.
    STREAMING_DIMS = ("win", "time")

    def _infer_output_sizes(self, model: torch.nn.Module, n_input: int) -> dict[str, int]:
        """Simple inference to get output channel size."""
        dummy_input = torch.zeros(1, 50, n_input, device=self._state.device)
        with torch.no_grad():
            output, _ = model(dummy_input)

        if isinstance(output, dict):
            return {k: v.shape[-1] for k, v in output.items()}
        else:
            return {"output": output.shape[-1]}

    def _reset_state(self, message: AxisArray) -> None:
        model_kwargs = dict(self.settings.model_kwargs or {})
        self._common_reset_state(message, model_kwargs)
        self._init_optimizer()
        self._validate_loss_keys(list(self._state.chan_ax.keys()))

        batch_size = 1 if message.data.ndim == 2 else message.data.shape[0]
        self.reset_hidden(batch_size)

    def _reset_segment(self, message: AxisArray) -> None:
        # Keep the (possibly trained) model; the hidden state describes samples before the gap.
        self.reset_hidden(1 if message.data.ndim == 2 else message.data.shape[0])

    def _maybe_reset_state(self, message: AxisArray, batch_size: int) -> bool:
        preserve_state = self.settings.preserve_state_across_windows
        if preserve_state == "auto":
            axes = message.axes
            if batch_size < 2:
                # Single window, so preserve
                preserve_state = True
            else:
                # (win, time, ch): windows accumulate along the stream dim; each spans the sequence dim.
                win_dim = resolve_stream_dim(message, self.STREAMING_DIMS)
                seq_dims = [d for d in message.dims if d not in (win_dim, feature_dim(message))]
                win_stride = getattr(axes.get(win_dim), "gain", None)
                if len(seq_dims) != 1 or win_stride is None or seq_dims[0] not in axes:
                    ez.logger.warning(
                        "Cannot read the window stride and length for auto preserve-state logic. Defaulting to reset."
                    )
                    preserve_state = False
                else:
                    # Calculate window length from the sequence axis length and gain
                    time_len = message.data.shape[message.get_axis_idx(seq_dims[0])]
                    gain = getattr(axes[seq_dims[0]], "gain", None)
                    if gain is None:
                        ez.logger.warning("Sequence axis gain not found, using default gain of 1.0.")
                        gain = 1.0  # fallback default
                    win_len = time_len * gain
                    # Preserve if windows do NOT overlap: stride >= window length
                    preserve_state = win_stride >= win_len

        # Preserve if windows do NOT overlap: stride >= window length
        if not preserve_state:
            self.reset_hidden(batch_size)
        else:
            # If preserving state, only reset if batch size isn't 1
            hx_batch_size = self._state.hx[0].shape[1] if isinstance(self._state.hx, tuple) else self._state.hx.shape[1]
            if hx_batch_size != 1:
                ez.logger.debug(f"Resetting hidden state due to batch size mismatch (hx: {hx_batch_size}, new: 1)")
                self.reset_hidden(1)
        return preserve_state

    def _process(self, message: AxisArray) -> list[AxisArray]:
        if 0 in message.data.shape:
            # No samples (e.g. an end-of-stream marker): the RNN cannot run on an empty sequence.
            dtype = np.float32 if self.settings.single_precision else np.float64
            return [
                replace(
                    message,
                    data=np.zeros((*message.data.shape[:-1], ax.data.shape[0]), dtype=dtype),
                    axes={**message.axes, feature_dim(message): ax},
                    key=key,
                    config_id=self._state.configs[key].update(message.config_id),
                )
                for key, ax in self._state.chan_ax.items()
            ]
        x = message.data
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(
                x,
                dtype=torch.float32 if self.settings.single_precision else torch.float64,
                device=self._state.device,
            )

        # Add batch dimension if missing
        x, added_batch_dim = self._ensure_batched(x)

        batch_size = x.shape[0]
        preserve_state = self._maybe_reset_state(message, batch_size)

        with torch.no_grad():
            # If we are preserving state and have multiple batches, process sequentially
            if preserve_state and batch_size > 1:
                y_data = {}
                for x_batch in x:
                    x_batch = x_batch.unsqueeze(0)
                    y, self._state.hx = self._state.model(x_batch, hx=self._state.hx)
                    for key, out in y.items():
                        if key not in y_data:
                            y_data[key] = []
                        y_data[key].append(out.cpu().numpy())
                # Concatenate outputs for each key
                y_data = {key: np.concatenate(outputs, axis=0) for key, outputs in y_data.items()}
            else:
                y, self._state.hx = self._state.model(x, hx=self._state.hx)
                y_data = {
                    key: (out.cpu().numpy().squeeze(0) if added_batch_dim else out.cpu().numpy())
                    for key, out in y.items()
                }

        return [
            replace(
                message,
                data=out,
                axes={**message.axes, feature_dim(message): self._state.chan_ax[key]},
                key=key,
                config_id=self._state.configs[key].update(message.config_id),
            )
            for key, out in y_data.items()
        ]

    def reset_hidden(self, batch_size: int) -> None:
        self._state.hx = self._state.model.init_hidden(batch_size, self._state.device)

    def _train_step(
        self,
        X: torch.Tensor,
        y_targ: dict[str, torch.Tensor],
        loss_fns: dict[str, torch.nn.Module],
        input_lens: torch.Tensor | None = None,
        target_lens: torch.Tensor | None = None,
    ) -> None:
        # Only when set: custom models need not accept input_lens.
        kwargs = {} if input_lens is None else {"input_lens": input_lens}
        y_pred, self._state.hx = self._state.model(X, hx=self._state.hx, **kwargs)
        if not isinstance(y_pred, dict):
            y_pred = {"output": y_pred}

        loss_weights = self.settings.loss_weights or {}
        losses = []
        for key in y_targ.keys():
            loss_fn = loss_fns.get(key)
            if loss_fn is None:
                raise ValueError(f"Loss function for key '{key}' is not defined.")
            if isinstance(loss_fn, torch.nn.CrossEntropyLoss):
                loss = loss_fn(y_pred[key].permute(0, 2, 1), y_targ[key].long())
            elif isinstance(loss_fn, torch.nn.CTCLoss):
                if input_lens is None or target_lens is None:
                    raise ValueError(
                        "CTCLoss needs input and target lengths: set batch_train=True and put 'data_len' and "
                        "'trigger_len' in the training message's attrs."
                    )
                # CTCLoss wants (T, N, C) log-probabilities.
                log_probs = torch.nn.functional.log_softmax(y_pred[key], dim=-1).permute(1, 0, 2)
                # Padded (N, S) targets. Flattening them would read the padding of one sequence as the
                # start of the next: CTCLoss's 1-D form expects the targets concatenated without padding.
                targets = y_targ[key]
                if targets.ndim == 3 and targets.shape[-1] == 1:
                    targets = targets.squeeze(-1)
                loss = loss_fn(log_probs, targets.long(), input_lengths=input_lens, target_lengths=target_lens)
            else:
                loss = loss_fn(y_pred[key], y_targ[key])
            weight = loss_weights.get(key, 1.0)
            losses.append(loss * weight)

        total_loss = sum(losses)
        ez.logger.debug(
            f"Training step loss: {total_loss.item()} (individual losses: {[loss.item() for loss in losses]})"
        )

        self._state.optimizer.zero_grad()
        total_loss.backward()
        self._state.optimizer.step()
        if self._state.scheduler is not None:
            self._state.scheduler.step()

    def partial_fit(self, message: AxisArray) -> None:
        self._state.model.train()

        X = self._to_tensor(message.data)

        # Add batch dimension if missing
        X, batched = self._ensure_batched(X)

        batch_size = X.shape[0]
        preserve_state = self._maybe_reset_state(message, batch_size)

        y_targ = message.attrs["trigger"].value
        if not isinstance(y_targ, dict):
            y_targ = {"output": y_targ}
        y_targ = {key: self._to_tensor(value) for key, value in y_targ.items()}
        # Add batch dimension to y_targ values if missing
        if batched:
            for key in y_targ:
                y_targ[key] = y_targ[key].unsqueeze(0)

        loss_fns = self.settings.loss_fn
        if loss_fns is None:
            raise ValueError("loss_fn must be provided in settings to use partial_fit")
        if not isinstance(loss_fns, dict):
            loss_fns = {k: loss_fns for k in y_targ.keys()}

        with torch.set_grad_enabled(True):
            if self.settings.batch_train:
                input_lens = message.attrs.get("data_len")
                target_lens = message.attrs.get("trigger_len")
                if (input_lens is None or target_lens is None) and any(
                    isinstance(fn, torch.nn.CTCLoss) for fn in loss_fns.values()
                ):
                    raise ValueError("CTCLoss needs 'data_len' and 'trigger_len' in the training message's attrs.")
                if input_lens is None:
                    ez.logger.warning(
                        "batch_train=True but 'data_len' is not in the training message's attrs: "
                        "every sequence is treated as full length, padding included."
                    )
                else:
                    # pack_padded_sequence wants its lengths on the CPU.
                    input_lens = torch.as_tensor(input_lens, dtype=torch.int64, device="cpu")
                if target_lens is not None:
                    target_lens = torch.as_tensor(target_lens, dtype=torch.int64, device="cpu")
                self.reset_hidden(batch_size)
                self._train_step(X, y_targ, loss_fns, input_lens=input_lens, target_lens=target_lens)
            elif preserve_state:
                self._train_step(X, y_targ, loss_fns)
            else:
                for i in range(batch_size):
                    self._train_step(
                        X[i].unsqueeze(0),
                        {key: value[i].unsqueeze(0) for key, value in y_targ.items()},
                        loss_fns,
                    )

        self._state.model.eval()
        if self.settings.reset_hidden_on_fit:
            self.reset_hidden(X.shape[0])


class RNNUnit(
    BaseAdaptiveTransformerUnit[
        RNNSettings,
        AxisArray,
        AxisArray,
        RNNProcessor,
    ]
):
    SETTINGS = RNNSettings

    @ez.subscriber(BaseAdaptiveTransformerUnit.INPUT_SIGNAL)
    @ez.publisher(BaseAdaptiveTransformerUnit.OUTPUT_SIGNAL)
    @profile_subpub(trace_oldest=False)
    async def on_signal(self, message: AxisArray) -> typing.AsyncGenerator:
        results = await self.processor.__acall__(message)
        for result in results:
            yield self.OUTPUT_SIGNAL, result
