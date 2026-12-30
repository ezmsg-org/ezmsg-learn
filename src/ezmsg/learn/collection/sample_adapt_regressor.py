"""Decode collection wired around a single regressor engine.

.. note::
   The regressor backends live behind optional extras. ``model_type="mlp"``
   needs ``ezmsg-learn[torch]`` and the River/sklearn model types need
   ``ezmsg-learn[sklearn]``; ``model_type="kalman"`` needs neither. The backend
   modules are imported only once a backend is selected, so an install carrying
   just one extra can still build the collection for that backend.
"""

from dataclasses import field

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import (
    BaseStatefulTransformer,
    BaseTransformerUnit,
    SampleTriggerMessage,
    processor_state,
    resolve_stream_dim,
    suppress_axis_deprecation,
    warn_axis_deprecated,
)
from ezmsg.sigproc.resample import ResampleSettings, ResampleUnit
from ezmsg.sigproc.util.segment import ConfigJoin
from ezmsg.sigproc.window import Window, WindowSettings
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from ezmsg.learn.process.flatten import Flatten, FlattenSettings
from ezmsg.learn.process.refit_kalman import (
    RefitKalmanFilterSettings,
    RefitKalmanFilterUnit,
)
from ezmsg.learn.process.seqseqsampler import SeqSeqSamplerSettings, SeqSeqSamplerUnit
from ezmsg.learn.util import AdaptiveLinearRegressor

from ..util import with_fingerprint

#: Default torch model class used when ``model_type == "mlp"``.
DEFAULT_TORCH_MODEL_CLASS = "ezmsg.learn.model.mlp.MLP"

#: Engines without an incremental sample path.
_TORCH_MODEL_TYPE = "mlp"
_KALMAN_MODEL_TYPE = "kalman"
_RIDGE_MODEL_TYPE = "ridge"


def _model_type_token(model_type) -> str:
    if isinstance(model_type, AdaptiveLinearRegressor):
        return model_type.value
    return str(model_type).strip().lower()


def _model_backend(model_type) -> str:
    """Only the linear backend accepts incremental samples."""
    token = _model_type_token(model_type)
    if token == _TORCH_MODEL_TYPE:
        return "torch"
    if token == _KALMAN_MODEL_TYPE:
        return "kalman"
    if token == _RIDGE_MODEL_TYPE:
        return "ridge"
    return "linear"


class DecodeOutputAdapterSettings(ez.Settings):
    output_labels: list | None = None
    """Channel labels for the decoded output. None -> generic ``ch0..chN``."""


@processor_state
class DecodeOutputAdapterState:
    ch_axis: AxisArray.CoordinateAxis | None = None
    configs: ConfigJoin | None = None
    """Derives the output's config_id from the input's and the output channel axis."""


class DecodeOutputAdapterProcessor(
    BaseStatefulTransformer[
        DecodeOutputAdapterSettings,
        AxisArray,
        AxisArray,
        DecodeOutputAdapterState,
    ]
):
    """Normalize a decoder output into a ``(time, ch)`` AxisArray.

    The torch (``{"output": ...}``-keyed) and Kalman (``["time", "state"]``)
    engines emit differently-shaped outputs than the River/sklearn regressor.
    This rebuilds a uniform ``(time, ch=output_labels)`` message — keyed
    ``<input>_pred`` like :class:`AdaptiveLinearRegressorUnit` — so downstream
    consumers see one contract regardless of backend.
    """

    def _reset_state(self, message: AxisArray) -> None:
        if self.settings.output_labels is not None:
            self.state.ch_axis = with_fingerprint(
                AxisArray.CoordinateAxis(data=np.asarray(self.settings.output_labels), dims=["ch"])
            )
        self.state.configs = ConfigJoin()

    def _process(self, message: AxisArray) -> AxisArray | None:
        data = np.asarray(message.data, dtype=float)
        if data.size == 0 and data.ndim < 2:
            return None

        if self.settings.output_labels is not None:
            n_outputs = len(self.settings.output_labels)
            data = data.reshape((-1, n_outputs))
            ch_axis = self.state.ch_axis
        else:
            # An explicit width rather than -1, so that an empty (end-of-stream) message reshapes too.
            width = int(np.prod(data.shape[1:]))
            data = data.reshape((data.shape[0], width)) if data.ndim > 1 else data.reshape((1, -1))
            ch_axis = with_fingerprint(
                AxisArray.CoordinateAxis(data=np.asarray([f"ch{i}" for i in range(data.shape[-1])]), dims=["ch"])
            )

        # The decoder engines carry the stream's axis through (kalman keeps the
        # input's; the torch path inherits the windower's). Require it rather than
        # silently emitting untimed samples — a missing stream axis means the
        # upstream layout changed and downstream timing/outlet behavior would be wrong.
        stream = resolve_stream_dim(message)
        if stream not in message.axes:
            raise ValueError(
                f"DecodeOutputAdapter expected a {stream!r} axis on the decoder output "
                f"(got dims={message.dims}, axes={list(message.axes)}); the upstream "
                "windowing/regressor layout changed."
            )
        return replace(
            message,
            data=data,
            dims=["time", "ch"],
            axes={"ch": ch_axis, "time": message.axes[stream]},
            key=f"{message.key}_pred",
            stream_dim="time",
            config_id=self.state.configs.update(message.config_id, own=(ch_axis.fingerprint,)),
        )


class DecodeOutputAdapter(
    BaseTransformerUnit[
        DecodeOutputAdapterSettings,
        AxisArray,
        AxisArray,
        DecodeOutputAdapterProcessor,
    ]
):
    SETTINGS = DecodeOutputAdapterSettings


class SampleAdaptRegressorSettings(ez.Settings):
    # Regressor backend/model. Accepts the AdaptiveLinearRegressor enum (or its
    # string value) for online fitting, plus "ridge", "mlp" and "kalman"
    # for fitted sklearn, torch and refit-Kalman inference, respectively.
    model_type: AdaptiveLinearRegressor | str = AdaptiveLinearRegressor.LINEAR
    """Regressor backend/model. Use ``ridge`` with a fitted Ridge or RidgeCV checkpoint for inference."""

    model_path: str | None = None
    """Optional path to a pre-trained checkpoint. Format depends on the
    backend: a pickled River/sklearn estimator, a ``torch.save`` artifact
    (mlp), or a pickled state-space matrix dict (kalman)."""

    model_kwargs: dict = field(default_factory=dict)
    """Extra kwargs passed to the underlying regressor."""

    # Torch (mlp) settings
    model_class: str = DEFAULT_TORCH_MODEL_CLASS
    """Fully-qualified torch model class used when ``model_type == "mlp"``."""

    device: str | None = None
    """Torch device for the mlp backend. None -> auto (cuda/mps/cpu)."""

    # Kalman settings
    steady_state: bool = True
    """Kalman steady-state gain flag, used when ``model_type == "kalman"``."""

    # Output adapter (mlp/kalman)
    output_labels: list | None = None
    """Decoded-output channel labels for the mlp/kalman adapter. None ->
    generic ``ch0..chN``."""

    # Resampling settings
    resample_axis: str | None = None
    """.. deprecated:: 1.6
        Scheduled for removal in 2.0. Resampling buffers along the dimension
        messages accumulate along, which now comes from
        :attr:`~ezmsg.util.messages.axisarray.AxisArray.stream_dim`."""

    def __post_init__(self) -> None:
        warn_axis_deprecated(self, "resample_axis", package="ezmsg-learn", removal="2.0")

    resample_buffer_duration: float = 2.0
    """Duration of the buffer for resampling in seconds."""

    # SeqSeqSampler settings
    sampler_max_buffer_dur: float = 5.0
    """Maximum buffer duration for the SeqSeqSampler in seconds."""

    decode_window_dur: float | None = None
    """Optional inference-side feature window duration in seconds."""

    decode_window_shift: float | None = None
    """Optional inference-side feature window shift in seconds."""


def _build_regressor_unit(settings: SampleAdaptRegressorSettings):
    """Factory: construct the single regressor unit for ``settings.model_type``.

    Returns the unit and the backend name used for configuration and wiring.
    """
    backend = _model_backend(settings.model_type)
    if backend == "torch":
        from ezmsg.learn.process.torch import TorchModelUnit

        return TorchModelUnit(), backend
    if backend == "kalman":
        return RefitKalmanFilterUnit(), backend
    if backend == "ridge":
        from ezmsg.learn.process.sklearn import SklearnModelUnit

        if not settings.model_path:
            raise ValueError("Ridge inference requires a fitted checkpoint in model_path")
        return SklearnModelUnit(), backend

    from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorUnit

    return AdaptiveLinearRegressorUnit(), backend


def _build_regressor_settings(backend: str, settings: SampleAdaptRegressorSettings):
    """Translate the collection settings into the selected backend's settings."""
    if backend == "torch":
        from ezmsg.learn.process.torch import TorchModelSettings

        return TorchModelSettings(
            model_class=settings.model_class,
            checkpoint_path=settings.model_path,
            model_kwargs=dict(settings.model_kwargs),
            device=settings.device,
        )
    if backend == "kalman":
        return RefitKalmanFilterSettings(
            checkpoint_path=settings.model_path,
            steady_state=settings.steady_state,
        )

    if backend == "ridge":
        from ezmsg.learn.process.sklearn import SklearnModelSettings

        return SklearnModelSettings(model_class="sklearn.linear_model.Ridge", checkpoint_path=settings.model_path)

    from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorSettings

    return AdaptiveLinearRegressorSettings(
        model_type=settings.model_type,
        settings_path=settings.model_path,
        model_kwargs=settings.model_kwargs,
    )


def build_sample_adapt_regressor(
    settings: SampleAdaptRegressorSettings,
) -> ez.Collection:
    """Build a decode collection wired around a single regressor engine.

    The backend (adaptive linear, fitted ridge, torch-mlp, or refit-Kalman) is selected
    from ``settings.model_type`` and the collection class is defined dynamically
    so the graph contains exactly the units that backend uses — no inert,
    declared-but-unwired units. The signal path (and, for the linear engine, the
    online-adaptation sample path) wire to that one unit, so there is no per-
    backend wiring to keep in sync.
    """
    regressor, backend = _build_regressor_unit(settings)
    use_window = settings.decode_window_dur is not None
    use_sample_path = backend == "linear"  # online-adaptation path (River/sklearn)
    needs_adapter = backend in ("torch", "kalman")
    # Even a one-bin checkpoint can receive (time, ch, feature) from replay.
    use_flatten = use_window or backend == "ridge"

    class SampleAdaptRegressor(ez.Collection):
        SETTINGS = SampleAdaptRegressorSettings

        INPUT_LABELS = ez.InputTopic(AxisArray)
        INPUT_SIGNAL = ez.InputTopic(AxisArray)
        INPUT_TRIGGER = ez.InputTopic(SampleTriggerMessage)
        OUTPUT_SIGNAL = ez.OutputTopic(AxisArray)

        REGRESSOR = regressor
        if use_window:
            WINDOW = Window()
        if use_flatten:
            FLATTEN = Flatten()
        if use_sample_path:
            RESAMPLE = ResampleUnit()
            SEQSEQSAMPLER = SeqSeqSamplerUnit()
        if needs_adapter:
            ADAPTER = DecodeOutputAdapter()

        def configure(self) -> None:
            self.REGRESSOR.apply_settings(_build_regressor_settings(backend, self.SETTINGS))

            if use_window:
                self.WINDOW.apply_settings(
                    WindowSettings(
                        # No `axis`: Window follows the stream's stream_dim, which
                        # is what "time" was standing in for.
                        newaxis="win",
                        window_dur=self.SETTINGS.decode_window_dur,
                        window_shift=self.SETTINGS.decode_window_shift,
                        # Window requires zero_pad_until="input" when
                        # window_shift is None (1:1 mode); "none" there only
                        # warns and is coerced to "input".
                        zero_pad_until="none" if self.SETTINGS.decode_window_shift is not None else "input",
                    )
                )
            if use_flatten:
                self.FLATTEN.apply_settings(
                    FlattenSettings(
                        preserve_axis="win" if use_window else "time",
                        sample_axis="time",
                        feature_axis="ch",
                    )
                )
            if use_sample_path:
                # Forwarding our own already-warned setting; warning again would
                # name a sigproc class for something set on ours.
                with suppress_axis_deprecation():
                    self.RESAMPLE.apply_settings(
                        ResampleSettings(
                            axis=self.SETTINGS.resample_axis,
                            max_chunk_delay=float("inf"),
                            fill_value="extrapolate",
                            buffer_duration=self.SETTINGS.resample_buffer_duration,
                        )
                    )
                self.SEQSEQSAMPLER.apply_settings(
                    SeqSeqSamplerSettings(
                        max_buffer_dur=self.SETTINGS.sampler_max_buffer_dur,
                    )
                )
            if needs_adapter:
                self.ADAPTER.apply_settings(DecodeOutputAdapterSettings(output_labels=self.SETTINGS.output_labels))

        def network(self) -> ez.NetworkDefinition:
            network = []
            if use_sample_path:
                # Online-adaptation sample path (River/sklearn only).
                network.extend(
                    [
                        (self.INPUT_LABELS, self.RESAMPLE.INPUT_SIGNAL),
                        (self.INPUT_SIGNAL, self.RESAMPLE.INPUT_REFERENCE),
                        (self.RESAMPLE.OUTPUT_SIGNAL, self.SEQSEQSAMPLER.INPUT_VALUE),
                        (self.INPUT_SIGNAL, self.SEQSEQSAMPLER.INPUT_SIGNAL),
                        (self.INPUT_TRIGGER, self.SEQSEQSAMPLER.INPUT_TRIGGER),
                        (self.SEQSEQSAMPLER.OUTPUT_SAMPLE, self.REGRESSOR.INPUT_SAMPLE),
                    ]
                )

            source = self.INPUT_SIGNAL
            if use_window:
                network.append((source, self.WINDOW.INPUT_SIGNAL))
                source = self.WINDOW.OUTPUT_SIGNAL
            if use_flatten:
                network.append((source, self.FLATTEN.INPUT_SIGNAL))
                source = self.FLATTEN.OUTPUT_SIGNAL
            network.append((source, self.REGRESSOR.INPUT_SIGNAL))

            # River and sklearn already emit (time, ch).
            if needs_adapter:
                network.append((self.REGRESSOR.OUTPUT_SIGNAL, self.ADAPTER.INPUT_SIGNAL))
                network.append((self.ADAPTER.OUTPUT_SIGNAL, self.OUTPUT_SIGNAL))
            else:
                network.append((self.REGRESSOR.OUTPUT_SIGNAL, self.OUTPUT_SIGNAL))

            return tuple(network)

    return SampleAdaptRegressor(settings=settings)
