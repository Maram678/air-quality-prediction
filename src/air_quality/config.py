"""Load and validate the YAML configuration."""

from pathlib import Path

import yaml

SPLIT_METHODS = ("chronological", "random")
SCALERS = ("power", "standard")

REQUIRED_KEYS = {
    "data": (
        "files",
        "separator",
        "decimal",
        "timestamp_columns",
        "timestamp_format",
        "missing_marker",
        "target",
        "exclude_features",
    ),
    "split": ("method", "test_fraction", "val_fraction", "random_state"),
    "preprocessing": ("scaler", "transform_target", "max_missing_fraction"),
    "model": ("hidden_units", "activations", "dropout", "optimizer"),
    "training": ("epochs", "batch_size", "early_stopping_patience", "output_dir"),
    "tuner": (
        "units",
        "dropout",
        "units_2",
        "optimizers",
        "max_epochs",
        "factor",
        "early_stopping_patience",
    ),
}


def load_config(path):
    """Read a YAML config file and check that it is complete and consistent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"Config file {path} must contain a YAML mapping.")
    validate_config(config)
    return config


def validate_config(config):
    """Raise an error with a specific message when a setting is missing or out of range."""
    if "seed" not in config:
        raise ValueError("Config is missing the top-level key 'seed'.")
    unknown = set(config) - set(REQUIRED_KEYS) - {"seed"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    for section, keys in REQUIRED_KEYS.items():
        if config.get(section) is None:
            raise ValueError(f"Config is missing the section '{section}'.")
        if not isinstance(config[section], dict):
            raise TypeError(f"Config section '{section}' must be a mapping.")
        missing = [key for key in keys if key not in config[section]]
        if missing:
            raise ValueError(f"Config section '{section}' is missing: {missing}")

    data = config["data"]
    if not data["files"] or not isinstance(data["files"], list):
        raise ValueError("data.files must be a non-empty list of CSV paths.")
    if not data["timestamp_columns"]:
        raise ValueError("data.timestamp_columns must name at least one column.")
    if data["target"] in data["exclude_features"]:
        raise ValueError("data.target must not be listed in data.exclude_features.")

    split = config["split"]
    if split["method"] not in SPLIT_METHODS:
        raise ValueError(f"split.method must be one of {SPLIT_METHODS}, got {split['method']!r}.")
    for key in ("test_fraction", "val_fraction"):
        if not 0.0 < float(split[key]) < 1.0:
            raise ValueError(f"split.{key} must be between 0 and 1, got {split[key]!r}.")

    preprocessing = config["preprocessing"]
    if preprocessing["scaler"] not in SCALERS:
        raise ValueError(
            f"preprocessing.scaler must be one of {SCALERS}, got {preprocessing['scaler']!r}."
        )
    if not 0.0 < float(preprocessing["max_missing_fraction"]) <= 1.0:
        raise ValueError("preprocessing.max_missing_fraction must be in (0, 1].")

    model = config["model"]
    if not model["hidden_units"] or len(model["hidden_units"]) != len(model["activations"]):
        raise ValueError("model.hidden_units and model.activations must have the same length.")
    if not 0.0 <= float(model["dropout"]) < 1.0:
        raise ValueError("model.dropout must be in [0, 1).")

    tuner = config["tuner"]
    for name in ("units", "dropout", "units_2"):
        space = tuner[name]
        if not isinstance(space, dict) or set(space) != {"min", "max", "step"}:
            raise ValueError(f"tuner.{name} must have exactly the keys min, max and step.")
        if space["min"] > space["max"] or space["step"] <= 0:
            raise ValueError(f"tuner.{name} needs min <= max and a positive step.")
    if not tuner["optimizers"]:
        raise ValueError("tuner.optimizers must list at least one optimizer.")


def save_config(config, path):
    """Write the config next to a run so evaluation and prediction use the same settings."""
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
