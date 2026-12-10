import numpy as np
import pytest
import sklearn.linear_model
from ezmsg.baseproc import SampleTriggerMessage
from ezmsg.sigproc.window import WindowSettings, WindowTransformer
from ezmsg.util.messages.axisarray import AxisArray, replace

from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorTransformer
from ezmsg.learn.process.flatten import FlattenTransformer


def _make_signal(n_times: int = 128, n_ch: int = 3, fs: float = 1000.0) -> tuple[np.ndarray, AxisArray]:
    X = np.arange(n_times * n_ch, dtype=float).reshape((n_times, n_ch))
    signal = AxisArray(
        data=X,
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=fs, offset=0.0),
            "ch": AxisArray.CoordinateAxis(data=np.array([f"X{idx}" for idx in range(n_ch)]), dims=["ch"]),
        },
        key="signal",
    )
    return X, signal


def _make_value(data: np.ndarray, gain: float, labels: list[str], key: str = "value") -> AxisArray:
    return AxisArray(
        data=data,
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=1.0 / gain, offset=0.0),
            "ch": AxisArray.CoordinateAxis(data=np.array(labels), dims=["ch"]),
        },
        key=key,
    )


def _make_sample(signal: AxisArray, value: AxisArray) -> AxisArray:
    gain = signal.axes["time"].gain
    dur = signal.data.shape[0] * gain
    trigger = SampleTriggerMessage(
        timestamp=0.0,
        period=(0.0, dur),
        value=value,
    )
    return replace(signal, attrs={"trigger": trigger})


@pytest.mark.parametrize("model_type", ["linear", "logistic", "sgd", "par"])
def test_adaptive_linear_regressor_single_output(model_type: str):
    X, signal = _make_signal()
    target_raw = X @ np.arange(1, X.shape[1] + 1, dtype=float) + (X.shape[1] + 1)
    if model_type == "logistic":
        target_raw = (target_raw > np.median(target_raw)).astype(int)
    value = _make_value(target_raw[:, None], gain=signal.axes["time"].gain, labels=["y"])

    proc = AdaptiveLinearRegressorTransformer(model_type=model_type)
    proc.partial_fit(_make_sample(signal, value))
    preds = proc(signal)

    assert isinstance(preds, AxisArray)
    assert preds.data.shape == (signal.data.shape[0], 1)


def test_adaptive_linear_regressor_multi_output_river_linear():
    X, signal = _make_signal()
    y = np.column_stack(
        [
            X @ np.array([1.0, 2.0, 3.0]) + 1.0,
            X @ np.array([-1.0, 0.5, 2.0]) - 3.0,
        ]
    )
    value = _make_value(y, gain=signal.axes["time"].gain, labels=["y0", "y1"])

    proc = AdaptiveLinearRegressorTransformer(model_type="linear")
    proc.partial_fit(_make_sample(signal, value))
    preds = proc(signal)

    assert isinstance(preds, AxisArray)
    assert preds.data.shape == (signal.data.shape[0], 2)


def test_adaptive_linear_regressor_rejects_changed_river_target_labels():
    X, signal = _make_signal()
    y = np.column_stack(
        [
            X @ np.array([1.0, 2.0, 3.0]) + 1.0,
            X @ np.array([-1.0, 0.5, 2.0]) - 3.0,
        ]
    )

    proc = AdaptiveLinearRegressorTransformer(model_type="linear")
    proc.partial_fit(_make_sample(signal, _make_value(y, gain=signal.axes["time"].gain, labels=["y0", "y1"])))

    changed_labels = _make_value(y, gain=signal.axes["time"].gain, labels=["y0", "y2"])
    with pytest.raises(ValueError, match="Target labels do not match model labels."):
        proc.partial_fit(_make_sample(signal, changed_labels))


def test_adaptive_linear_regressor_predicts_from_checkpoint_before_partial_fit(tmp_path):
    X, signal = _make_signal()
    y = X @ np.array([1.0, 2.0, 3.0]) + 1.0
    model = sklearn.linear_model.SGDRegressor(random_state=0, max_iter=1000, tol=1e-3)
    model.fit(X, y)

    checkpoint_path = tmp_path / "adaptive_linear_regressor.pkl"
    with checkpoint_path.open("wb") as f:
        import pickle

        pickle.dump(model, f)

    proc = AdaptiveLinearRegressorTransformer(model_type="sgd", settings_path=str(checkpoint_path))
    preds = proc(signal)

    assert isinstance(preds, AxisArray)
    assert preds.data.shape == (signal.data.shape[0], 1)
    assert preds.axes["ch"].data.tolist() == ["ch0"]


def test_adaptive_linear_regressor_predicts_from_windowed_flattened_checkpoint(tmp_path):
    X, signal = _make_signal(n_times=10, n_ch=2, fs=10.0)
    win_len = 3
    X_win = np.stack([X[idx : idx + win_len].reshape(-1) for idx in range(len(X) - win_len + 1)])
    y = (X_win @ np.arange(1, X_win.shape[1] + 1, dtype=float)).reshape(-1, 1)

    model = sklearn.linear_model.SGDRegressor(random_state=0, max_iter=1000, tol=1e-3)
    model.fit(X_win, y.ravel())

    checkpoint_path = tmp_path / "adaptive_linear_regressor_windowed.pkl"
    with checkpoint_path.open("wb") as f:
        import pickle

        pickle.dump(model, f)

    windowing = WindowTransformer(
        WindowSettings(
            axis="time",
            newaxis="win",
            window_dur=win_len * signal.axes["time"].gain,
            window_shift=signal.axes["time"].gain,
        )
    )
    flatten = FlattenTransformer(preserve_axis="win", sample_axis="time", feature_axis="ch")
    proc = AdaptiveLinearRegressorTransformer(model_type="sgd", settings_path=str(checkpoint_path))

    preds = proc(flatten(windowing(signal)))

    assert isinstance(preds, AxisArray)
    assert preds.dims == ["time", "ch"]
    assert preds.data.shape == (len(X) - win_len + 1, 1)


@pytest.mark.parametrize("model_type", ["linear", "sgd"])
def test_adaptive_linear_regressor_emits_nothing_before_training(model_type: str):
    """#33: an untrained regressor returned a bare placeholder message instead of nothing."""
    _, signal = _make_signal()
    assert AdaptiveLinearRegressorTransformer(model_type=model_type)(signal) is None


def test_par_uses_sgd_regressor_without_passive_aggressive_class(monkeypatch):
    """model_type='par' works on scikit-learn 1.10+ where PassiveAggressiveRegressor is removed."""
    import warnings

    monkeypatch.delattr(sklearn.linear_model, "PassiveAggressiveRegressor", raising=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        proc = AdaptiveLinearRegressorTransformer(model_type="par")

    model = proc.state.model
    assert isinstance(model, sklearn.linear_model.SGDRegressor)
    assert model.loss == "epsilon_insensitive"
    assert model.penalty is None
    assert model.learning_rate == "pa1"
    assert model.eta0 == 1.0


def test_par_translates_legacy_and_sgd_kwargs(monkeypatch):
    monkeypatch.delattr(sklearn.linear_model, "PassiveAggressiveRegressor", raising=False)

    legacy = AdaptiveLinearRegressorTransformer(
        model_type="par",
        model_kwargs={"C": 0.25, "loss": "squared_epsilon_insensitive", "epsilon": 0.05},
    ).state.model
    assert isinstance(legacy, sklearn.linear_model.SGDRegressor)
    assert legacy.loss == "epsilon_insensitive"
    assert legacy.learning_rate == "pa2"
    assert legacy.eta0 == 0.25
    assert legacy.epsilon == 0.05
    assert legacy.penalty is None

    modern = AdaptiveLinearRegressorTransformer(
        model_type="par",
        model_kwargs={"eta0": 0.5, "learning_rate": "pa2"},
    ).state.model
    assert isinstance(modern, sklearn.linear_model.SGDRegressor)
    assert modern.loss == "epsilon_insensitive"
    assert modern.learning_rate == "pa2"
    assert modern.eta0 == 0.5
    assert modern.penalty is None


def test_par_rejects_conflicting_kwargs():
    with pytest.raises(ValueError, match="not both"):
        AdaptiveLinearRegressorTransformer(model_type="par", model_kwargs={"C": 0.5, "eta0": 0.5})

    with pytest.raises(ValueError, match="learning_rate='pa2'"):
        AdaptiveLinearRegressorTransformer(
            model_type="par",
            model_kwargs={"loss": "squared_epsilon_insensitive", "learning_rate": "pa1"},
        )
