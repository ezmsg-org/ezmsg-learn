import typing

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import (
    BaseAdaptiveTransformer,
    BaseAdaptiveTransformerUnit,
    processor_state,
)
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from .._optional import missing_extra
from ..model.mlp_old import MLP
from ..util import feature_dim, with_fingerprint

try:
    import torch
    import torch.nn
except ImportError as exc:
    raise missing_extra("torch", __name__) from exc


class MLPSettings(ez.Settings):
    hidden_channels: list[int]
    """List of the hidden channel dimensions"""

    norm_layer: typing.Callable[..., torch.nn.Module] | None = None
    """Norm layer that will be stacked on top of the linear layer. If None this layer won’t be used."""

    activation_layer: typing.Callable[..., torch.nn.Module] | None = torch.nn.ReLU
    """Activation function which will be stacked on top of the normalization layer (if not None),
    otherwise on top of the linear layer. If None this layer won’t be used."""

    inplace: bool | None = None
    """Parameter for the activation layer, which can optionally do the operation in-place.
    Default is None, which uses the respective default values of the activation_layer and Dropout layer."""

    bias: bool = True
    """Whether to use bias in the linear layer."""

    dropout: float = 0.0
    """The probability for the dropout layer."""

    single_precision: bool = True

    learning_rate: float = 0.001

    scheduler_gamma: float = 0.999
    """Learning scheduler decay rate. Set to 0.0 to disable the scheduler."""

    checkpoint_path: str | None = None
    """
    Path to a checkpoint file containing model weights.
    If None, the model will be initialized with random weights.
    """


@processor_state
class MLPState:
    model: MLP | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    template: AxisArray | None = None
    device: object | None = None
    configs: ConfigChain | None = None
    """Derives the output's config_id from the input's and the output channel axis."""


class MLPProcessor(BaseAdaptiveTransformer[MLPSettings, AxisArray, AxisArray, MLPState]):
    def _reset_segment(self, message: AxisArray) -> None:
        # All state is the (possibly trained) model and its optimizer; a gap does not invalidate them.
        pass

    def _hash_message(self, message: AxisArray) -> int:
        # The model is built for the number of input features; input is cast to the settings' dtype.
        # The feature dim's name matters too: the output axis is built under it.
        return hash((feature_dim(message), message.data.shape[-1]))

    def _reset_state(self, message: AxisArray) -> None:
        # Create the model
        self._state.model = MLP(
            in_channels=message.data.shape[-1],
            hidden_channels=self.settings.hidden_channels,
            norm_layer=self.settings.norm_layer,
            activation_layer=self.settings.activation_layer,
            inplace=self.settings.inplace,
            bias=self.settings.bias,
            dropout=self.settings.dropout,
        )

        # Load model weights from checkpoint if specified
        if self.settings.checkpoint_path is not None:
            try:
                checkpoint = torch.load(self.settings.checkpoint_path)
                self._state.model.load_state_dict(checkpoint["model_state_dict"])
            except Exception as e:
                raise RuntimeError(f"Failed to load checkpoint from {self.settings.checkpoint_path}: {str(e)}")

        # Set the model to evaluation mode by default
        self._state.model.eval()

        # Create the optimizer
        self._state.optimizer = torch.optim.Adam(self._state.model.parameters(), lr=self.settings.learning_rate)

        # Update the optimizer from checkpoint if it exists
        if self.settings.checkpoint_path is not None:
            try:
                checkpoint = torch.load(self.settings.checkpoint_path)
                if "optimizer_state_dict" in checkpoint:
                    self._state.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception as e:
                raise RuntimeError(f"Failed to load optimizer from {self.settings.checkpoint_path}: {str(e)}")

        # TODO: Should the model be moved to a device before the next line?
        self._state.device = next(self.state.model.parameters()).device

        # Optionally create the learning rate scheduler
        self._state.scheduler = (
            torch.optim.lr_scheduler.ExponentialLR(self._state.optimizer, gamma=self.settings.scheduler_gamma)
            if self.settings.scheduler_gamma > 0.0
            else None
        )

        # Create the output channel axis for reuse in each output.
        n_output_channels = self.settings.hidden_channels[-1]
        self._state.chan_ax = with_fingerprint(
            AxisArray.CoordinateAxis(
                data=np.array([f"ch{_}" for _ in range(n_output_channels)]), dims=[feature_dim(message)]
            )
        )
        self._state.configs = ConfigChain(self._state.chan_ax.fingerprint, self.settings.single_precision)

    def save_checkpoint(self, path: str) -> None:
        """Save the current model state to a checkpoint file.

        Args:
            path: Path where the checkpoint will be saved
        """
        checkpoint = {
            "model_state_dict": self._state.model.state_dict(),
            "optimizer_state_dict": self._state.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        dtype = torch.float32 if self.settings.single_precision else torch.float64
        return torch.tensor(data, dtype=dtype, device=self._state.device)

    def partial_fit(self, message: AxisArray) -> None:
        self._state.model.train()

        # TODO: loss_fn should be determined by setting
        loss_fn = torch.nn.functional.mse_loss

        X = self._to_tensor(message.data)
        y_targ = self._to_tensor(message.attrs["trigger"].value)

        with torch.set_grad_enabled(True):
            self._state.model.train()
            y_pred = self.state.model(X)
            loss = loss_fn(y_pred, y_targ)

            self.state.optimizer.zero_grad()
            loss.backward()
            self.state.optimizer.step()  # Update weights
            if self.state.scheduler is not None:
                self.state.scheduler.step()  # Update learning rate

        self._state.model.eval()

    def _process(self, message: AxisArray) -> AxisArray:
        data = message.data
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(
                data,
                dtype=torch.float32 if self.settings.single_precision else torch.float64,
            )

        with torch.no_grad():
            output = self.state.model(data.to(self.state.device))

        return replace(
            message,
            data=output.cpu().numpy(),
            axes={
                **message.axes,
                feature_dim(message): self.state.chan_ax,
            },
            config_id=self.state.configs.update(message.config_id),
        )


class MLPUnit(
    BaseAdaptiveTransformerUnit[
        MLPSettings,
        AxisArray,
        AxisArray,
        MLPProcessor,
    ]
):
    SETTINGS = MLPSettings
