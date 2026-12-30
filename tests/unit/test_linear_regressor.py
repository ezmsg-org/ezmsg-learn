import pickle

import numpy as np
import pytest
from ezmsg.baseproc import SampleTriggerMessage
from ezmsg.util.messages.axisarray import AxisArray, compute_config_id, replace
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV

from ezmsg.learn.process.linear_regressor import LinearRegressorTransformer


@pytest.mark.parametrize("model_type", ["ridge", "linear"])
def test_linear_regressor(model_type: str):
    n_ch = 3
    dur = 1.0
    fs = 1000.0
    n_times = int(dur * fs)

    model_coefs = np.arange(n_ch * 2).reshape((n_ch, 2)) + 1
    X = np.arange(np.prod((n_times, n_ch))).reshape((n_times, n_ch)).astype(float)
    y = np.dot(X, model_coefs) + (n_ch + 1)

    value_axarr = AxisArray(
        data=y,
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=fs, offset=0),
            "ch": AxisArray.CoordinateAxis(data=np.array(["x", "y"]), dims=["ch"]),
        },
        key="value",
    )
    sig_axarr = AxisArray(
        data=X + 0.1 * np.random.randn(*X.shape),
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=fs, offset=0),
            "ch": AxisArray.CoordinateAxis(data=np.array([f"X{_}" for _ in range(n_ch)]), dims=["ch"]),
        },
        key="signal",
    )
    samp_trig = SampleTriggerMessage(
        timestamp=0.0,
        period=(0.0, dur),
        value=value_axarr,
    )
    samp = replace(sig_axarr, attrs={"trigger": samp_trig})

    proc = LinearRegressorTransformer(model_type=model_type)
    proc.partial_fit(samp)
    preds = proc(replace(sig_axarr, data=X + 0.1 * np.random.randn(*X.shape)))
    rss = ((samp_trig.value.data - preds.data) ** 2).sum()
    tss = ((samp_trig.value.data - samp_trig.value.data.mean()) ** 2).sum()
    rsq = 1 - rss / tss
    assert rsq > 0.99


def test_linear_regressor_emits_nothing_before_training():
    """#33: an untrained regressor returned a bare placeholder message instead of nothing."""
    sig = AxisArray(np.zeros((10, 3)), dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=100.0)})
    assert LinearRegressorTransformer(model_type="ridge")(sig) is None


@pytest.mark.parametrize("estimator", [LinearRegression, Ridge, RidgeCV])
@pytest.mark.parametrize("targets", [1, 2])
def test_checkpoint_predicts_without_training(tmp_path, estimator, targets):
    x = np.random.default_rng(3).normal(size=(32, 4))
    y = x[:, 0] if targets == 1 else x[:, :2]
    model = estimator().fit(x, y)
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(model))
    proc = LinearRegressorTransformer(settings_path=str(path))
    signal = AxisArray(
        data=x,
        dims=["t", "feat"],
        axes={"t": AxisArray.TimeAxis(fs=50), "feat": AxisArray.CoordinateAxis(data=np.arange(4), dims=["feat"])},
        key="input",
        stream_dim="t",
    )
    signal = replace(signal, config_id=compute_config_id(signal))
    empty = proc(replace(signal, data=x[:0]))
    expected = model.predict(x)
    assert empty.data.shape == expected[:0].shape
    signal = replace(signal, axes={**signal.axes, "t": AxisArray.TimeAxis(fs=50, offset=2.0)}, segment=2)
    result = proc(signal)
    np.testing.assert_allclose(result.data, expected)
    assert result.stream_dim == "t"
    assert result.axes["t"] == signal.axes["t"]
    assert result.segment == signal.segment
    assert result.key == "input_pred"
    assert result.config_id is not None
    assert result.dims == (["t"] if targets == 1 else ["t", "feat"])
    if targets == 2:
        assert result.axes["feat"].data.tolist() == ["ch0", "ch1"]
    with pytest.raises(ValueError, match="expects 4 features, but got 3"):
        proc(AxisArray(x[:, :3], dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=50)}))


def test_unfitted_checkpoint_waits_for_training(tmp_path):
    path = tmp_path / "unfitted.pkl"
    path.write_bytes(pickle.dumps(Ridge()))
    proc = LinearRegressorTransformer(settings_path=str(path))
    x = AxisArray(np.ones((10, 3)), dims=["time", "ch"], axes={"time": AxisArray.TimeAxis(fs=50)})
    assert proc(x) is None
