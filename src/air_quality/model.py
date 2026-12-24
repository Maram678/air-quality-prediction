"""Keras network, Hyperband tuner and model loading.

TensorFlow and keras-tuner are imported inside the functions so that data preparation, metrics and
the tests work without them.
"""

from pathlib import Path

import numpy as np

INSTALL_HINT = 'Install the training dependencies with: pip install -e ".[train]"'


def _keras():
    try:
        from tensorflow import keras
    except ImportError as error:
        raise ImportError(
            f"TensorFlow is needed to build, train or load the network. {INSTALL_HINT}"
        ) from error
    return keras


def _keras_tuner():
    try:
        import keras_tuner
    except ImportError as error:
        raise ImportError(
            f"keras-tuner is needed for the hyperparameter search. {INSTALL_HINT}"
        ) from error
    return keras_tuner


def build_model(n_features, model_config):
    """Build and compile the fixed dense regression network described in the config."""
    keras = _keras()
    model = keras.Sequential()
    model.add(keras.Input(shape=(n_features,)))
    for units, activation in zip(model_config["hidden_units"], model_config["activations"]):
        if activation == "leaky_relu":
            # LeakyReLU is a layer in Keras, not an activation name, as in the notebook.
            model.add(keras.layers.Dense(units))
            model.add(keras.layers.LeakyReLU())
        else:
            model.add(keras.layers.Dense(units, activation=activation))
        if model_config["dropout"] > 0:
            model.add(keras.layers.Dropout(model_config["dropout"]))
    model.add(keras.layers.Dense(1))
    model.compile(optimizer=model_config["optimizer"], loss="mse", metrics=["mse"])
    return model


def build_tunable_model(hp, n_features, tuner_config):
    """Build the two-hidden-layer network whose widths, dropout and optimizer are searched."""
    keras = _keras()
    units, dropout, units_2 = (
        tuner_config["units"],
        tuner_config["dropout"],
        tuner_config["units_2"],
    )
    model = keras.Sequential()
    model.add(keras.Input(shape=(n_features,)))
    model.add(
        keras.layers.Dense(
            hp.Int("units", min_value=units["min"], max_value=units["max"], step=units["step"]),
            activation="relu",
        )
    )
    model.add(
        keras.layers.Dropout(
            hp.Float(
                "dropout",
                min_value=dropout["min"],
                max_value=dropout["max"],
                step=dropout["step"],
            )
        )
    )
    model.add(
        keras.layers.Dense(
            hp.Int(
                "units_2",
                min_value=units_2["min"],
                max_value=units_2["max"],
                step=units_2["step"],
            ),
            activation="sigmoid",
        )
    )
    model.add(keras.layers.Dense(1))
    model.compile(
        optimizer=hp.Choice("optimizer", values=list(tuner_config["optimizers"])),
        loss="mse",
        metrics=["mse"],
    )
    return model


def build_tuner(n_features, tuner_config, directory, seed):
    """Create the Hyperband tuner that minimises validation loss."""
    keras_tuner = _keras_tuner()
    return keras_tuner.Hyperband(
        lambda hp: build_tunable_model(hp, n_features, tuner_config),
        objective="val_loss",
        max_epochs=tuner_config["max_epochs"],
        factor=tuner_config["factor"],
        seed=seed,
        directory=str(directory),
        project_name="hyperband",
        # Without this a second run silently reloads the trials of the first one.
        overwrite=True,
    )


def early_stopping(patience):
    """Early stopping on validation loss that keeps the best weights."""
    return _keras().callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )


def best_checkpoint(path):
    """Checkpoint callback that keeps only the weights with the lowest validation loss."""
    return _keras().callbacks.ModelCheckpoint(
        filepath=str(path), monitor="val_loss", save_best_only=True
    )


def load_model(path):
    """Load a saved Keras model, with a clear error when the file is absent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing trained model: {path}. Run `python -m air_quality.train` first."
        )
    return _keras().models.load_model(str(path))


def predict_array(model, features):
    """Run a model on a feature array and return a flat float array."""
    return np.asarray(model.predict(features, verbose=0), dtype=float).reshape(-1)
