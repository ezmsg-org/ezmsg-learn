import importlib
import pickle
import typing
from enum import Enum

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import (
    BaseAdaptiveTransformer,
    BaseAdaptiveTransformerUnit,
    processor_state,
)
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray, compute_config_id
from ezmsg.util.messages.util import replace

from .._optional import missing_extra
from ..util import feature_dim, with_fingerprint

try:
    import pandas as pd
except ImportError as exc:
    raise missing_extra("sklearn", __name__) from exc


class PredictMethod(str, Enum):
    PREDICT = "predict"
    PREDICT_PROBA = "predict_proba"


class SklearnModelSettings(ez.Settings):
    model_class: str
    """
    Full path to the sklearn model class
    Example: 'sklearn.linear_model.LinearRegression'
    """
    model_kwargs: dict[str, typing.Any] = None
    """
    Additional keyword arguments to pass to the model constructor.
    Example: {'fit_intercept': True, 'normalize': False}
    """
    checkpoint_path: str | None = None
    """
    Path to a checkpoint file to load the model from.
    If provided, the model will be initialized from this checkpoint.
    Example: 'path/to/checkpoint.pkl'
    """
    partial_fit_classes: np.ndarray | None = None
    """
    The full list of classes to use for partial_fit calls.
    This must be provided to use `partial_fit` with classifiers.
    """
    predict_method: PredictMethod = PredictMethod.PREDICT
    """
    Inference method used to produce the output.

    - ``"predict"`` (default): hard predictions, one value per sample. Output is
      unchanged from earlier versions.
    - ``"predict_proba"``: per-class posterior probabilities. The output ``ch``
      axis has one column per class and is relabeled to the model's ``classes_``.
      Requires a classifier exposing ``predict_proba`` (sklearn) or
      ``predict_proba_many`` (River). Use this when a downstream consumer needs
      the full posterior vector rather than a single hard label.
    """


@processor_state
class SklearnModelState:
    model: typing.Any = None
    chan_ax: AxisArray.CoordinateAxis | None = None
    configs: ConfigChain | None = None
    """Derives the output's config_id from the input's and ``chan_ax``."""


class SklearnModelProcessor(BaseAdaptiveTransformer[SklearnModelSettings, AxisArray, AxisArray, SklearnModelState]):
    """
    Processor that wraps a scikit-learn, River, or HMMLearn model for use in the ezmsg framework.

    This processor supports:
    - `fit`, `partial_fit`, or River's `learn_many`/`learn_one` for training.
    - `predict`, River's `predict_many`, or `predict_one` for inference.
    - Optional model checkpoint loading and saving.

    The processor reads features from the input's last dimension (``"ch"`` usually) and writes
    its predictions along a dimension of the same name.

    See :class:`SklearnModelSettings` for configuration options.

    Example::

        processor = SklearnModelProcessor(
            settings=SklearnModelSettings(
                model_class='sklearn.linear_model.SGDClassifier',
                model_kwargs={'loss': 'log_loss'},
                partial_fit_classes=np.array([0, 1]),
            )
        )
    """

    def _init_model(self) -> None:
        module_path, class_name = self.settings.model_class.rsplit(".", 1)
        model_cls = getattr(importlib.import_module(module_path), class_name)
        kwargs = self.settings.model_kwargs or {}
        self._state.model = model_cls(**kwargs)

    def save_checkpoint(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self._state.model, f)

    def load_checkpoint(self, path: str) -> None:
        try:
            with open(path, "rb") as f:
                self._state.model = pickle.load(f)
        except Exception as e:
            ez.logger.error(f"Failed to load model from {path}: {str(e)}")
            raise RuntimeError(f"Failed to load model from {path}: {str(e)}") from e

    def _reset_state(self, message: AxisArray) -> None:
        # Validate: raises ValueError on an unknown method; plain strings are accepted.
        PredictMethod(self.settings.predict_method)
        # Try loading from checkpoint first
        if self.settings.checkpoint_path:
            self.load_checkpoint(self.settings.checkpoint_path)
            n_input = message.data.shape[-1]
            if hasattr(self._state.model, "n_features_in_"):
                expected = self._state.model.n_features_in_
                if expected != n_input:
                    raise ValueError(f"Model expects {expected} features, but got {n_input}")
        else:
            # No checkpoint, initialize from scratch
            self._init_model()
        # Rebuilt from the new model's first output.
        self._state.chan_ax = None

    def _hash_message(self, message: AxisArray) -> int:
        # The model is built for a number of input features; channel labels, key and dtype do not matter to it.
        # Not the feature dim's name either: fit(X, y) sizes the model against a stand-in (time, ch) message.
        return message.data.shape[-1]

    def _reset_segment(self, message: AxisArray) -> None:
        # All state is the (possibly trained) model, which a gap in the data does not invalidate.
        pass

    def partial_fit(self, message: AxisArray) -> None:
        X = message.data
        y = message.attrs["trigger"].value
        # Reset on a new feature count, exactly as for a signal message (so the first call keeps this fit).
        self._prepare_state(message)
        if hasattr(self._state.model, "partial_fit"):
            kwargs = {}
            if self.settings.partial_fit_classes is not None:
                kwargs["classes"] = self.settings.partial_fit_classes
            self._state.model.partial_fit(X, y, **kwargs)
        elif hasattr(self._state.model, "learn_many"):
            df_X = pd.DataFrame(message.data, columns=[f"f{i}" for i in range(message.data.shape[1])])
            target = message.attrs["trigger"].value
            target_axis = target.axes.get(feature_dim(target)) if isinstance(target, AxisArray) else None
            name = target_axis.data[0] if hasattr(target_axis, "data") else "target"
            ser_y = pd.Series(
                data=np.asarray(message.attrs["trigger"].value.data).flatten(),
                name=name,
            )
            self._state.model.learn_many(df_X, ser_y)
        elif hasattr(self._state.model, "learn_one"):
            # river's random forest does not support learn_many
            for xi, yi in zip(X, y):
                features = {f"f{i}": xi[i] for i in range(len(xi))}
                self._state.model.learn_one(features, yi)
        else:
            raise NotImplementedError("Model does not support partial_fit or learn_many")

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        dummy_msg = AxisArray(
            data=X,
            dims=["time", "ch"],
            axes={
                "time": AxisArray.TimeAxis(fs=1.0),
                "ch": AxisArray.CoordinateAxis(
                    data=np.array([f"ch_{i}" for i in range(X.shape[1])]),
                    dims=["ch"],
                ),
            },
        )
        # Reset on a new feature count, exactly as for a signal message (so the first call keeps this fit).
        self._prepare_state(replace(dummy_msg, config_id=compute_config_id(dummy_msg)))
        if hasattr(self._state.model, "fit"):
            self._state.model.fit(X, y)
        elif hasattr(self._state.model, "learn_many"):
            df_X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
            ser_y = pd.Series(y.flatten(), name="target")
            self._state.model.learn_many(df_X, ser_y)
        elif hasattr(self._state.model, "learn_one"):
            # river's random forest does not support learn_many
            for xi, yi in zip(X, y):
                features = {f"f{i}": xi[i] for i in range(len(xi))}
                self._state.model.learn_one(features, yi)
        else:
            raise NotImplementedError("Model does not support fit or learn_many")

    def _process(self, message: AxisArray) -> AxisArray | None:
        if self._state.model is None:
            return None
        X = message.data
        original_shape = X.shape
        n_input = X.shape[-1]

        # Ensure X is 2D
        X = X.reshape(-1, n_input)
        if hasattr(self._state.model, "n_features_in_"):
            expected = self._state.model.n_features_in_
            if expected != n_input:
                raise ValueError(f"Model expects {expected} features, but got {n_input}")

        classes = getattr(self._state.model, "classes_", None)
        if X.shape[0] == 0:
            # No samples (e.g. an end-of-stream marker): nothing to predict, and models refuse to.
            if self._state.chan_ax is None:
                return None
            y_pred = np.zeros((0, self._state.chan_ax.data.shape[0]))
        elif self.settings.predict_method == PredictMethod.PREDICT_PROBA:
            if hasattr(self._state.model, "predict_proba"):
                y_pred = np.asarray(self._state.model.predict_proba(X))
            elif hasattr(self._state.model, "predict_proba_many"):  # River classifiers
                df_X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
                proba = self._state.model.predict_proba_many(df_X)
                # River has no classes_: its columns are the classes, in the order it first saw them.
                if self._state.chan_ax is None:
                    classes = proba.columns.to_numpy()
                else:
                    # ponytail: a class first seen after the labels were fixed is dropped; rebuild the
                    # processor (or pass partial_fit_classes up front) if the class set can grow.
                    proba = proba.reindex(columns=self._state.chan_ax.data, fill_value=0.0)
                y_pred = proba.to_numpy()
            else:
                raise NotImplementedError(
                    f"Model {type(self._state.model).__name__} does not support "
                    "predict_proba (or River predict_proba_many)."
                )
        elif hasattr(self._state.model, "predict"):
            y_pred = self._state.model.predict(X)
        elif hasattr(self._state.model, "predict_many"):
            df_X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
            y_pred = self._state.model.predict_many(df_X)
            y_pred = np.array(list(y_pred))
        elif hasattr(self._state.model, "predict_one"):
            # river's random forest does not support predict_many
            y_pred = np.array([self._state.model.predict_one({f"f{i}": xi[i] for i in range(len(xi))}) for xi in X])
        else:
            raise NotImplementedError("Model does not support predict or predict_many")

        # For scalar outputs, ensure the output is 2D
        if y_pred.ndim == 1:
            y_pred = y_pred[:, np.newaxis]

        output_shape = original_shape[:-1] + (y_pred.shape[-1],)
        y_pred = y_pred.reshape(output_shape)

        if self._state.chan_ax is None:
            if (
                self.settings.predict_method == PredictMethod.PREDICT_PROBA
                and classes is not None
                and len(classes) == output_shape[1]
            ):
                chan_labels = np.asarray(classes)
            else:
                chan_labels = np.arange(output_shape[1])
            self._state.chan_ax = with_fingerprint(
                AxisArray.CoordinateAxis(data=chan_labels, dims=[feature_dim(message)])
            )
            self._state.configs = ConfigChain(self._state.chan_ax.fingerprint, y_pred.dtype.str)

        return replace(
            message,
            data=y_pred,
            axes={**message.axes, feature_dim(message): self._state.chan_ax},
            config_id=self._state.configs.update(message.config_id),
        )


class SklearnModelUnit(BaseAdaptiveTransformerUnit[SklearnModelSettings, AxisArray, AxisArray, SklearnModelProcessor]):
    """
    Unit wrapper for the `SklearnModelProcessor`.

    This unit provides a plug-and-play interface for using a scikit-learn or River model
    in an ezmsg graph-based system. It takes in `AxisArray` inputs and outputs predictions
    in the same format, optionally performing training via `partial_fit` or `fit`.

    Example::

        unit = SklearnModelUnit(
            settings=SklearnModelSettings(
                model_class='sklearn.linear_model.SGDClassifier',
                model_kwargs={'loss': 'log_loss'},
                partial_fit_classes=np.array([0, 1]),
            )
        )
    """

    SETTINGS = SklearnModelSettings
