"""Stages resolve the stream dim and read features from the last dim, whatever they are called (#36).

Each test runs a stage on a ``(time, ch)`` message and on the same message with its dims renamed,
and expects the same numbers, with the outputs laid out along the renamed dims.
"""

import pickle

import numpy as np
import pytest
import torch
from ezmsg.baseproc import SampleTriggerMessage
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

RENAME = {"time": "t", "ch": "feat", "win": "w"}


def _rename(msg: AxisArray, mapping: dict = RENAME) -> AxisArray:
    axes = {}
    for name, ax in msg.axes.items():
        if hasattr(ax, "dims"):  # CoordinateAxis
            ax = replace(ax, dims=[mapping.get(d, d) for d in ax.dims])
        axes[mapping.get(name, name)] = ax
    stream = msg.stream_dim or ("win" if "win" in msg.dims else "time")
    return replace(msg, dims=[mapping.get(d, d) for d in msg.dims], axes=axes, stream_dim=mapping.get(stream, stream))


def _signal(n_time: int = 64, n_ch: int = 3, fs: float = 100.0, key: str = "signal") -> AxisArray:
    rng = np.random.default_rng(0)
    return AxisArray(
        rng.standard_normal((n_time, n_ch)),
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=fs),
            "ch": AxisArray.CoordinateAxis(data=np.array([f"c{i}" for i in range(n_ch)]), dims=["ch"]),
        },
        key=key,
    )


def _sample(signal: AxisArray, n_out: int = 2) -> AxisArray:
    """``signal`` with a linear target of ``n_out`` columns attached as its trigger value."""
    weights = np.arange(1.0, 1.0 + signal.data.shape[1] * n_out).reshape(signal.data.shape[1], n_out)
    labels = np.array([f"y{i}" for i in range(n_out)])
    value = replace(
        signal,
        data=signal.data @ weights,
        axes={**signal.axes, "ch": AxisArray.CoordinateAxis(data=labels, dims=["ch"])},
        key="value",
    )
    trigger = SampleTriggerMessage(timestamp=0.0, period=(0.0, 1.0), value=value)
    return replace(signal, attrs={"trigger": trigger})


def _rename_sample(sample: AxisArray) -> AxisArray:
    trigger = sample.attrs["trigger"]
    return replace(
        _rename(sample),
        attrs={"trigger": replace(trigger, value=_rename(trigger.value))},
    )


def _assert_same_numbers_renamed_layout(std: AxisArray, renamed: AxisArray) -> None:
    np.testing.assert_allclose(renamed.data, std.data, rtol=1e-6)
    assert renamed.dims == [RENAME.get(d, d) for d in std.dims]
    assert "ch" not in renamed.axes and "time" not in renamed.axes


def test_sklearn_model():
    from ezmsg.learn.process.sklearn import SklearnModelProcessor

    sig = _signal()
    y = sig.data @ np.array([1.0, -2.0, 0.5])

    def run(msg):
        proc = SklearnModelProcessor(model_class="sklearn.linear_model.LinearRegression")
        proc.fit(sig.data, y)
        return proc(msg)

    std, renamed = run(sig), run(_rename(sig))
    _assert_same_numbers_renamed_layout(std, renamed)
    assert renamed.axes["feat"].dims == ["feat"]


def test_linear_regressor():
    from ezmsg.learn.process.linear_regressor import LinearRegressorTransformer

    sample = _sample(_signal())

    def run(samp, sig):
        proc = LinearRegressorTransformer(model_type="ridge")
        proc.partial_fit(samp)
        return proc(sig)

    std = run(sample, _signal())
    renamed = run(_rename_sample(sample), _rename(_signal()))
    _assert_same_numbers_renamed_layout(std, renamed)
    assert renamed.stream_dim == "t"
    assert renamed.axes["t"] == _rename(_signal()).axes["t"]


@pytest.mark.parametrize("model_type", ["linear", "sgd"])
def test_adaptive_linear_regressor(model_type):
    from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorTransformer

    sample = _sample(_signal(), n_out=1)

    def run(samp, sig):
        kwargs = {"random_state": 0} if model_type == "sgd" else {}
        proc = AdaptiveLinearRegressorTransformer(model_type=model_type, model_kwargs=kwargs)
        proc.partial_fit(samp)
        return proc(sig)

    std = run(sample, _signal())
    renamed = run(_rename_sample(sample), _rename(_signal()))
    _assert_same_numbers_renamed_layout(std, renamed)
    assert list(renamed.axes["feat"].data) == ["y0"]


def test_adaptive_linear_regressor_from_checkpoint(tmp_path):
    """With no target message to copy, the prediction takes the signal's dim names."""
    import sklearn.linear_model

    from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorTransformer

    sig = _signal()
    model = sklearn.linear_model.SGDRegressor().fit(sig.data, sig.data[:, 0])
    path = tmp_path / "sgd.pkl"
    path.write_bytes(pickle.dumps(model))
    out = AdaptiveLinearRegressorTransformer(model_type="sgd", settings_path=str(path))(_rename(sig))
    assert out.dims == ["t", "feat"] and out.stream_dim == "t"


def _torch_proc(cls, **kwargs):
    torch.manual_seed(0)
    return cls(single_precision=True, **kwargs)


def _windows(n_win: int = 3, n_time: int = 20, n_ch: int = 4) -> AxisArray:
    return AxisArray(
        np.random.default_rng(1).standard_normal((n_win, n_time, n_ch)).astype(np.float32),
        dims=["win", "time", "ch"],
        axes={
            "win": AxisArray.LinearAxis(unit="s", gain=1.0),
            "time": AxisArray.TimeAxis(fs=100.0),
            "ch": AxisArray.CoordinateAxis(data=np.array([f"c{i}" for i in range(n_ch)]), dims=["ch"]),
        },
        stream_dim="win",
    )


def test_rnn():
    from ezmsg.learn.process.rnn import RNNProcessor

    kwargs = {"model_kwargs": {"hidden_size": 8, "output_size": 2}, "preserve_state_across_windows": False}
    std = _torch_proc(RNNProcessor, device="cpu", **kwargs)(_windows())
    renamed = _torch_proc(RNNProcessor, device="cpu", **kwargs)(_rename(_windows()))
    for s, r in zip(std, renamed):
        _assert_same_numbers_renamed_layout(s, r)


def test_rnn_auto_preserve_reads_the_renamed_window_axes():
    """Windows 1 s apart, each 0.2 s long, do not overlap: the hidden state carries over."""
    from ezmsg.learn.process.rnn import RNNProcessor

    proc = _torch_proc(RNNProcessor, device="cpu", model_kwargs={"hidden_size": 8, "output_size": 2})
    msg = _rename(_windows())
    proc(msg)
    assert proc._maybe_reset_state(msg, batch_size=3) is True


def test_transformer():
    from ezmsg.learn.process.transformer import TransformerProcessor

    kwargs = {"model_kwargs": {"hidden_size": 8, "encoder_layers": 1, "output_size": 2}}
    sig = replace(_signal(n_time=20, n_ch=4), data=_signal(n_time=20, n_ch=4).data.astype(np.float32))
    std = _torch_proc(TransformerProcessor, device="cpu", **kwargs)(sig)
    renamed = _torch_proc(TransformerProcessor, device="cpu", **kwargs)(_rename(sig))
    for s, r in zip(std, renamed):
        _assert_same_numbers_renamed_layout(s, r)


def test_mlp_old():
    from ezmsg.learn.process.mlp_old import MLPProcessor

    sig = replace(_signal(), data=_signal().data.astype(np.float32))
    std = _torch_proc(MLPProcessor, hidden_channels=[8, 2])(sig)
    renamed = _torch_proc(MLPProcessor, hidden_channels=[8, 2])(_rename(sig))
    _assert_same_numbers_renamed_layout(std, renamed)


def test_refit_kalman(tmp_path):
    from ezmsg.learn.process.refit_kalman import RefitKalmanFilterProcessor, RefitKalmanFilterSettings

    path = tmp_path / "kalman.pkl"
    path.write_bytes(
        pickle.dumps(
            {
                "A_state_transition_matrix": np.array([[1.0, 0.1], [0.0, 1.0]]),
                "W_process_noise_covariance": np.eye(2) * 0.05,
                "H_observation_matrix": np.eye(2),
                "Q_measurement_noise_covariance": np.eye(2) * 0.1,
            }
        )
    )

    def run(msg):
        return RefitKalmanFilterProcessor(RefitKalmanFilterSettings(checkpoint_path=str(path)))(msg)

    sig = _signal(n_time=10, n_ch=2)
    std, renamed = run(sig), run(_rename(sig))
    np.testing.assert_allclose(renamed.data, std.data)
    assert std.dims == ["time", "state"] and renamed.dims == ["t", "state"]


def test_seqseq_sampler():
    from ezmsg.learn.process.seqseqsampler import SeqSeqSampler

    def run(signal, value):
        sampler = SeqSeqSampler(max_buffer_dur=1.0)
        sampler._update_buffer(signal, "signal")
        sampler._update_buffer(value, "value")
        sample, _ = sampler._process_trigger(SampleTriggerMessage(timestamp=0.0, period=(0.0, 0.25)))
        return sample

    signal, value = _signal(n_time=50), _signal(n_time=50, n_ch=1, key="value")
    std, renamed = run(signal, value), run(_rename(signal), _rename(value))
    _assert_same_numbers_renamed_layout(std, renamed)
    _assert_same_numbers_renamed_layout(std.attrs["trigger"].value, renamed.attrs["trigger"].value)
