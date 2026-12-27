"""The shipped configs load, and invalid settings are rejected with a specific message."""

import copy

import pytest
import yaml
from conftest import REPO_ROOT

from air_quality.config import load_config, save_config, validate_config

CONFIG_DIR = REPO_ROOT / "configs"


@pytest.mark.parametrize(
    "name",
    [
        "default.yaml",
        "original_protocol.yaml",
        "tapds.yaml",
        "default_longer_search.yaml",
        "tapds_longer_training.yaml",
    ],
)
def test_shipped_configs_are_valid(name):
    config = load_config(CONFIG_DIR / name)
    assert not any("/kaggle" in file for file in config["data"]["files"])
    assert config["data"]["target"] not in config["data"]["exclude_features"]


def test_default_config_values():
    config = load_config(CONFIG_DIR / "default.yaml")

    assert config["data"]["target"] == "C6H6(GT)"
    assert config["data"]["missing_marker"] == -200
    assert config["data"]["decimal"] == ","
    assert config["split"]["method"] == "chronological"
    # Network and search space of the original notebook.
    assert config["model"] == {
        "hidden_units": [64, 128],
        "activations": ["leaky_relu", "sigmoid"],
        "dropout": 0.2,
        "optimizer": "adam",
    }
    assert config["tuner"]["units"] == {"min": 32, "max": 256, "step": 32}
    assert config["tuner"]["max_epochs"] == 10 and config["tuner"]["factor"] == 3


def test_original_protocol_config_restores_the_notebook_split_and_features():
    config = load_config(CONFIG_DIR / "original_protocol.yaml")
    assert config["split"]["method"] == "random"
    assert config["split"]["random_state"] == 6
    assert config["data"]["exclude_features"] == []


def test_tapds_config_describes_three_station_files():
    config = load_config(CONFIG_DIR / "tapds.yaml")
    assert len(config["data"]["files"]) == 3
    assert config["data"]["target"] == "PM2.5"
    assert config["preprocessing"]["scaler"] == "standard"
    assert config["data"]["missing_marker"] == -9999
    assert config["data"]["timestamp_format"] == "%m/%d/%Y %H:%M"


def test_missing_file_and_non_mapping_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "absent.yaml")
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    with pytest.raises(TypeError, match="YAML mapping"):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("split", "method", "kfold", "split.method"),
        ("split", "test_fraction", 1.2, "split.test_fraction"),
        ("split", "val_fraction", 0, "split.val_fraction"),
        ("preprocessing", "scaler", "minmax", "preprocessing.scaler"),
        ("preprocessing", "max_missing_fraction", 0, "max_missing_fraction"),
        ("model", "activations", ["relu"], "same length"),
        ("model", "dropout", 1.0, "model.dropout"),
        ("data", "files", [], "data.files"),
        ("data", "timestamp_columns", [], "timestamp_columns"),
        ("data", "exclude_features", ["C6H6(GT)"], "exclude_features"),
        ("tuner", "units", {"min": 64, "max": 32, "step": 32}, "tuner.units"),
        ("tuner", "dropout", {"min": 0.2, "max": 0.5}, "tuner.dropout"),
        ("tuner", "optimizers", [], "tuner.optimizers"),
    ],
)
def test_invalid_values_are_rejected(section, key, value, message):
    config = copy.deepcopy(load_config(CONFIG_DIR / "default.yaml"))
    config[section][key] = value
    with pytest.raises(ValueError, match=message):
        validate_config(config)


def test_missing_and_unknown_keys_are_rejected():
    config = load_config(CONFIG_DIR / "default.yaml")

    without_key = copy.deepcopy(config)
    del without_key["training"]["epochs"]
    with pytest.raises(ValueError, match="'training' is missing"):
        validate_config(without_key)

    without_section = copy.deepcopy(config)
    del without_section["tuner"]
    with pytest.raises(ValueError, match="missing the section 'tuner'"):
        validate_config(without_section)

    with pytest.raises(TypeError, match="'model' must be a mapping"):
        validate_config({**config, "model": ["dense"]})
    with pytest.raises(ValueError, match="Unknown config sections"):
        validate_config({**config, "augmentation": {}})
    with pytest.raises(ValueError, match="'seed'"):
        validate_config({key: value for key, value in config.items() if key != "seed"})


def test_saved_config_loads_back_unchanged(tmp_path):
    config = load_config(CONFIG_DIR / "default.yaml")
    path = tmp_path / "config.yaml"
    save_config(config, path)
    assert load_config(path) == config
    assert yaml.safe_load(path.read_text())["data"]["target"] == "C6H6(GT)"


@pytest.mark.parametrize(
    ("base", "variant", "changed"),
    [
        ("default.yaml", "default_longer_search.yaml", {"tuner", "training"}),
        ("tapds.yaml", "tapds_longer_training.yaml", {"tuner", "training"}),
    ],
)
def test_improvement_configs_change_only_training_settings(base, variant, changed):
    base_config = load_config(CONFIG_DIR / base)
    variant_config = load_config(CONFIG_DIR / variant)
    differing = {key for key in base_config if base_config[key] != variant_config[key]}
    assert differing == changed
    # Same search space and network; only epochs, patience, budget and output folder differ.
    for key in ("units", "dropout", "units_2", "optimizers"):
        assert base_config["tuner"][key] == variant_config["tuner"][key]
    assert base_config["training"]["batch_size"] == variant_config["training"]["batch_size"]
    assert base_config["training"]["output_dir"] != variant_config["training"]["output_dir"]
