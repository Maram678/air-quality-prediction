"""Train the network, or search its hyperparameters with Hyperband.

Fixed network:  python -m air_quality.train --config configs/default.yaml
Hyperband:      python -m air_quality.train --config configs/default.yaml --tune
"""

import argparse
from pathlib import Path

from air_quality.config import load_config, save_config
from air_quality.data import load_dataset, make_split, save_split
from air_quality.metrics import regression_metrics
from air_quality.model import (
    best_checkpoint,
    build_model,
    build_tuner,
    early_stopping,
    load_model,
    predict_array,
)
from air_quality.preprocessing import Preprocessor, build_arrays
from air_quality.utils import set_seed, write_json

MODEL_FILE = "model.keras"
PREPROCESSOR_FILE = "preprocessor.joblib"
SPLIT_FILE = "split.json"
CONFIG_FILE = "config.yaml"


def fit_fixed_model(config, arrays, run_dir):
    """Train the network from the config and return the weights with the best validation loss."""
    settings = config["training"]
    model = build_model(arrays.features["train"].shape[1], config["model"])
    history = model.fit(
        arrays.features["train"],
        arrays.targets["train"],
        validation_data=(arrays.features["val"], arrays.targets["val"]),
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        callbacks=[
            early_stopping(settings["early_stopping_patience"]),
            best_checkpoint(run_dir / MODEL_FILE),
        ],
        verbose=2,
    )
    write_json(
        run_dir / "history.json",
        {key: [float(value) for value in values] for key, values in history.history.items()},
    )
    # The checkpoint, not the in-memory model, is what evaluate and predict will load.
    return load_model(run_dir / MODEL_FILE)


def fit_tuned_model(config, arrays, run_dir):
    """Run the Hyperband search on train/validation data and save the best trial's model."""
    settings = config["tuner"]
    tuner = build_tuner(
        arrays.features["train"].shape[1], settings, run_dir / "tuner", config["seed"]
    )
    callbacks = []
    if settings["early_stopping_patience"] is not None:
        callbacks.append(early_stopping(settings["early_stopping_patience"]))
    # The test split is never passed to the tuner: trials are ranked on the validation split.
    tuner.search(
        arrays.features["train"],
        arrays.targets["train"],
        validation_data=(arrays.features["val"], arrays.targets["val"]),
        batch_size=config["training"]["batch_size"],
        callbacks=callbacks,
        verbose=2,
    )
    best = tuner.get_best_hyperparameters(num_trials=1)[0].values
    write_json(run_dir / "best_hyperparameters.json", best)
    print("Best hyperparameters:", best)
    model = tuner.get_best_models(num_models=1)[0]
    model.save(str(run_dir / MODEL_FILE))
    return model


def train(config, tune=False):
    """Prepare the data, fit the model and write every artefact of the run to its folder."""
    set_seed(config["seed"])
    run_dir = Path(config["training"]["output_dir"]) / ("tuned" if tune else "baseline")
    run_dir.mkdir(parents=True, exist_ok=True)

    frame, report = load_dataset(config["data"])
    split = make_split(frame, config["split"])
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    arrays = build_arrays(frame, split, preprocessor)
    print("Cleaning:", report)
    print(
        f"Split ({config['split']['method']}): {len(split.train)} train, {len(split.val)} "
        f"validation, {len(split.test)} test rows"
    )
    print(f"Features ({len(preprocessor.feature_names_)}): {preprocessor.feature_names_}")
    if preprocessor.dropped_features_:
        print(f"Dropped as too sparse in training: {preprocessor.dropped_features_}")

    save_config(config, run_dir / CONFIG_FILE)
    save_split(run_dir / SPLIT_FILE, split, frame, config["split"]["method"])
    preprocessor.save(run_dir / PREPROCESSOR_FILE)

    fit = fit_tuned_model if tune else fit_fixed_model
    model = fit(config, arrays, run_dir)

    predictions = preprocessor.inverse_transform_target(
        predict_array(model, arrays.features["val"])
    )
    val_metrics = regression_metrics(arrays.raw_targets["val"], predictions)
    write_json(run_dir / "val_metrics.json", val_metrics)
    print("Validation metrics (original units):", val_metrics)
    print(
        f"Run saved to {run_dir}. Test metrics: python -m air_quality.evaluate --run-dir {run_dir}"
    )
    return run_dir


def parse_args(argv=None):
    """Parse the command-line arguments of the training entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="run the Hyperband search instead of training the fixed network",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point for `python -m air_quality.train`."""
    args = parse_args(argv)
    train(load_config(args.config), tune=args.tune)


if __name__ == "__main__":
    main()
