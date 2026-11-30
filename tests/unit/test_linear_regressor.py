import numpy as np
import pytest
from ezmsg.baseproc import SampleTriggerMessage
from ezmsg.util.messages.axisarray import AxisArray, replace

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
