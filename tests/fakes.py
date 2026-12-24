"""Stand-ins for TensorFlow/Keras and keras-tuner that record how they are called.

They let the tests run the training, evaluation and prediction entry points end to end and check
which data reaches the model and the tuner. They do not show that real Keras accepts the calls.
"""

import pickle
import sys
import types

import numpy as np


class Recorder:
    """Everything the stub libraries were asked to do during one test."""

    def __init__(self):
        self.models = []
        self.tuners = []


class FakeLayer:
    def __init__(self, kind, *args, **kwargs):
        self.kind, self.args, self.kwargs = kind, args, kwargs

    def describe(self):
        return (self.kind, *self.args, *sorted(self.kwargs.items()))


class FakeHistory:
    def __init__(self, history):
        self.history = history


class FakeModel:
    """Records layers and fit calls; `fit` solves least squares so predictions are meaningful."""

    def __init__(self):
        self.layers, self.compile_kwargs, self.fit_calls = [], None, []
        self.weights = None

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, **kwargs):
        self.compile_kwargs = kwargs

    def fit(self, x, y, validation_data=None, callbacks=(), **kwargs):
        self.fit_calls.append({"x": x, "y": y, "validation_data": validation_data, **kwargs})
        design = np.column_stack([x, np.ones(len(x))])
        self.weights, *_ = np.linalg.lstsq(design, y, rcond=None)
        for callback in callbacks:
            if callback.kind == "ModelCheckpoint":
                self.save(callback.kwargs["filepath"])
        val_x, val_y = validation_data
        return FakeHistory(
            {
                "loss": [float(np.mean((self.predict(x).ravel() - y) ** 2))],
                "val_loss": [float(np.mean((self.predict(val_x).ravel() - val_y) ** 2))],
            }
        )

    def predict(self, x, verbose=0):
        return (np.column_stack([x, np.ones(len(x))]) @ self.weights).reshape(-1, 1)

    def save(self, path):
        with open(path, "wb") as handle:
            pickle.dump(self.weights, handle)


class FakeHyperParameters:
    """Returns the lower bound of every search dimension and remembers the dimensions.

    Method names are capitalised because that is the keras-tuner API.
    """

    def __init__(self):
        self.space, self.values = {}, {}

    def Int(self, name, min_value, max_value, step):
        return self._register(name, {"min": min_value, "max": max_value, "step": step}, min_value)

    def Float(self, name, min_value, max_value, step):
        return self._register(name, {"min": min_value, "max": max_value, "step": step}, min_value)

    def Choice(self, name, values):
        return self._register(name, list(values), values[0])

    def _register(self, name, space, value):
        self.space[name], self.values[name] = space, value
        return value


class FakeHyperband:
    def __init__(self, hypermodel, **kwargs):
        self.hypermodel, self.kwargs = hypermodel, kwargs
        self.search_calls, self.hp, self.model = [], FakeHyperParameters(), None

    def search(self, x, y, validation_data=None, callbacks=(), **kwargs):
        self.search_calls.append(
            {"x": x, "y": y, "validation_data": validation_data, "callbacks": callbacks, **kwargs}
        )
        self.model = self.hypermodel(self.hp)
        self.model.fit(x, y, validation_data=validation_data)

    def get_best_hyperparameters(self, num_trials=1):
        return [self.hp]

    def get_best_models(self, num_models=1):
        return [self.model]


def install(monkeypatch):
    """Put the stub `tensorflow` and `keras_tuner` modules into sys.modules for one test."""
    recorder = Recorder()

    def sequential():
        model = FakeModel()
        recorder.models.append(model)
        return model

    def load_model(path):
        model = FakeModel()
        with open(path, "rb") as handle:
            model.weights = pickle.load(handle)
        return model

    def hyperband(hypermodel, **kwargs):
        tuner = FakeHyperband(hypermodel, **kwargs)
        recorder.tuners.append(tuner)
        return tuner

    def layer(kind):
        return lambda *args, **kwargs: FakeLayer(kind, *args, **kwargs)

    keras = types.SimpleNamespace(
        Sequential=sequential,
        Input=layer("Input"),
        layers=types.SimpleNamespace(
            Dense=layer("Dense"), LeakyReLU=layer("LeakyReLU"), Dropout=layer("Dropout")
        ),
        callbacks=types.SimpleNamespace(
            EarlyStopping=layer("EarlyStopping"), ModelCheckpoint=layer("ModelCheckpoint")
        ),
        models=types.SimpleNamespace(load_model=load_model),
    )
    tensorflow = types.ModuleType("tensorflow")
    tensorflow.keras = keras
    tensorflow.random = types.SimpleNamespace(set_seed=lambda seed: None)
    keras_tuner = types.ModuleType("keras_tuner")
    keras_tuner.Hyperband = hyperband

    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    monkeypatch.setitem(sys.modules, "keras_tuner", keras_tuner)
    return recorder
