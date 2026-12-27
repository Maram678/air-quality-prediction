"""Command-line parsing and the train -> evaluate -> predict flow.

TensorFlow and keras-tuner are replaced by the recording stubs in ``fakes.py``, so these tests check
which data and settings reach Keras, not that a real network trains.
"""

import importlib.util
import json
import subprocess
import sys

import fakes
import numpy as np
import pandas as pd
import pytest
from conftest import REPO_ROOT, TARGET, make_uci_values, write_uci_csv

from air_quality import evaluate, model, predict, train
from air_quality.config import save_config
from air_quality.data import load_dataset, make_split
from air_quality.preprocessing import Preprocessor, build_arrays


def expected_arrays(config):
    """Arrays built independently of the training code, to compare with what the stubs received."""
    frame, _ = load_dataset(config["data"])
    split = make_split(frame, config["split"])
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    return frame, split, build_arrays(frame, split, preprocessor)


def test_train_cli_arguments():
    args = train.parse_args([])
    assert args.config == "configs/default.yaml" and args.tune is False
    args = train.parse_args(["--config", "configs/tapds.yaml", "--tune"])
    assert args.config == "configs/tapds.yaml" and args.tune is True


def test_evaluate_cli_arguments():
    args = evaluate.parse_args(["--run-dir", "outputs/run"])
    assert args.run_dir == "outputs/run" and args.permutation_repeats == 0
    args = evaluate.parse_args(["--run-dir", "outputs/run", "--permutation-repeats", "10"])
    assert args.permutation_repeats == 10
    with pytest.raises(SystemExit):
        evaluate.parse_args([])


def test_predict_cli_arguments():
    args = predict.parse_args(["--run-dir", "outputs/run", "--input", "new.csv"])
    assert (args.run_dir, args.input, args.output) == ("outputs/run", "new.csv", "predictions.csv")
    with pytest.raises(SystemExit):
        predict.parse_args(["--run-dir", "outputs/run"])


def test_importing_the_package_does_not_import_tensorflow():
    code = (
        "import sys; import air_quality.train, air_quality.evaluate, air_quality.predict; "
        "assert 'tensorflow' not in sys.modules and 'keras_tuner' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is not None, reason="TensorFlow is installed"
)
def test_missing_tensorflow_gives_an_install_hint(config):
    with pytest.raises(ImportError, match="pip install"):
        model.build_model(10, config["model"])


def test_fixed_network_layers_follow_the_config(monkeypatch, config):
    recorder = fakes.install(monkeypatch)
    model.build_model(10, config["model"])

    built = recorder.models[0]
    assert [layer.describe() for layer in built.layers] == [
        ("Input", ("shape", (10,))),
        ("Dense", 64),
        ("LeakyReLU",),
        ("Dropout", 0.2),
        ("Dense", 128, ("activation", "sigmoid")),
        ("Dropout", 0.2),
        ("Dense", 1),
    ]
    assert built.compile_kwargs == {"optimizer": "adam", "loss": "mse", "metrics": ["mse"]}


def test_training_validates_on_the_validation_split_and_saves_the_run(monkeypatch, config):
    recorder = fakes.install(monkeypatch)
    run_dir = train.train(config)
    _, split, arrays = expected_arrays(config)

    assert run_dir.name == "baseline"
    for name in (
        "config.yaml",
        "split.json",
        "preprocessor.joblib",
        "model.keras",
        "history.json",
        "val_metrics.json",
    ):
        assert (run_dir / name).is_file(), name

    (call,) = recorder.models[0].fit_calls
    np.testing.assert_array_equal(call["x"], arrays.features["train"])
    np.testing.assert_array_equal(call["y"], arrays.targets["train"])
    np.testing.assert_array_equal(call["validation_data"][0], arrays.features["val"])
    np.testing.assert_array_equal(call["validation_data"][1], arrays.targets["val"])
    assert call["epochs"] == 100 and call["batch_size"] == 32

    saved = json.loads((run_dir / "split.json").read_text())
    assert saved["method"] == "chronological"
    assert saved["indices"]["test"] == split.test.tolist()
    assert set(json.loads((run_dir / "val_metrics.json").read_text())) == {
        "mae",
        "mse",
        "rmse",
        "r2",
    }


def test_tuner_never_sees_the_test_split(monkeypatch, config):
    recorder = fakes.install(monkeypatch)
    run_dir = train.train(config, tune=True)
    _, split, arrays = expected_arrays(config)

    (tuner,) = recorder.tuners
    assert tuner.kwargs["objective"] == "val_loss"
    assert tuner.kwargs["max_epochs"] == 10 and tuner.kwargs["factor"] == 3
    assert tuner.kwargs["overwrite"] is True and tuner.kwargs["seed"] == config["seed"]
    assert tuner.hp.space == {
        "units": {"min": 32, "max": 256, "step": 32},
        "dropout": {"min": 0.2, "max": 0.5, "step": 0.1},
        "units_2": {"min": 32, "max": 128, "step": 32},
        "optimizer": ["adam", "sgd"],
    }

    (call,) = tuner.search_calls
    np.testing.assert_array_equal(call["x"], arrays.features["train"])
    np.testing.assert_array_equal(call["validation_data"][0], arrays.features["val"])
    np.testing.assert_array_equal(call["validation_data"][1], arrays.targets["val"])
    assert len(call["validation_data"][0]) == len(split.val) != len(split.test)
    assert call["callbacks"] == []  # the default config searches without early stopping

    assert run_dir.name == "tuned" and (run_dir / "model.keras").is_file()
    best = json.loads((run_dir / "best_hyperparameters.json").read_text())
    assert set(best) == {"units", "dropout", "units_2", "optimizer"}
    assert [layer.describe() for layer in tuner.model.layers] == [
        ("Input", ("shape", (10,))),
        ("Dense", 32, ("activation", "relu")),
        ("Dropout", 0.2),
        ("Dense", 32, ("activation", "sigmoid")),
        ("Dense", 1),
    ]


def test_evaluate_reports_model_and_baselines_on_the_saved_test_split(monkeypatch, config):
    fakes.install(monkeypatch)
    run_dir = train.train(config)
    results = evaluate.evaluate(run_dir, permutation_repeats=2)
    frame, split, arrays = expected_arrays(config)

    assert results["split_method"] == "chronological"
    assert results["rows"] == {name: len(idx) for name, idx in split.as_dict().items()}
    assert set(results["test"]) == {
        "model",
        "model_on_transformed_target",
        "baseline_train_mean",
        "baseline_persistence",
    }

    y_test = arrays.raw_targets["test"]
    train_mean = arrays.raw_targets["train"].mean()
    assert results["test"]["baseline_train_mean"]["mae"] == pytest.approx(
        np.abs(y_test - train_mean).mean()
    )
    # Persistence: the value one row earlier, which for the first test row is a validation row.
    previous = frame[TARGET].to_numpy()[split.test - 1]
    assert results["test"]["baseline_persistence"]["mae"] == pytest.approx(
        np.abs(y_test - previous).mean()
    )
    # The stub fits least squares, enough to beat a constant on this synthetic data.
    assert results["test"]["model"]["rmse"] < results["test"]["baseline_train_mean"]["rmse"]
    assert set(results["permutation_importance_mse_increase"]) == set(results["features"])
    assert json.loads((run_dir / "test_metrics.json").read_text()) == results

    table = pd.read_csv(run_dir / "test_predictions.csv", parse_dates=["timestamp"])
    assert list(table.columns) == ["timestamp", "station", "measured", "predicted", "previous_value"]
    np.testing.assert_allclose(table["measured"], y_test)
    np.testing.assert_allclose(table["previous_value"], previous)
    assert (table["timestamp"] == frame["timestamp"].iloc[split.test].to_numpy()).all()
    predicted_mae = np.abs(table["measured"] - table["predicted"]).mean()
    assert predicted_mae == pytest.approx(results["test"]["model"]["mae"])


def test_random_split_run_has_no_persistence_baseline(monkeypatch, config):
    fakes.install(monkeypatch)
    config["split"]["method"] = "random"
    run_dir = train.train(config)
    results = evaluate.evaluate(run_dir)

    assert results["split_method"] == "random"
    assert "baseline_persistence" not in results["test"]
    assert "baseline_train_mean" in results["test"]
    assert "previous_value" not in pd.read_csv(run_dir / "test_predictions.csv").columns


def test_evaluate_refuses_data_that_differs_from_the_training_run(monkeypatch, config, uci_csv):
    fakes.install(monkeypatch)
    run_dir = train.train(config)
    write_uci_csv(uci_csv, make_uci_values(n_rows=200))

    with pytest.raises(ValueError, match="no longer matches"):
        evaluate.evaluate(run_dir)


def test_predict_writes_one_prediction_per_row_in_original_units(monkeypatch, config, tmp_path):
    fakes.install(monkeypatch)
    run_dir = train.train(config)

    new_values = make_uci_values(n_rows=48, seed=1)
    new_csv, output = tmp_path / "new_readings.csv", tmp_path / "predictions.csv"
    write_uci_csv(new_csv, new_values, start="2005-05-01 00:00:00")
    result = predict.predict(run_dir, new_csv, output)

    # Rows whose target is the -200 marker are still predicted: the target is not an input.
    assert len(result) == 48
    column = f"predicted_{TARGET}"
    assert list(result.columns) == ["timestamp", "station", column]
    assert np.isfinite(result[column]).all()
    # Back in micrograms per cubic metre: the same range as the readings, not standardised units.
    known = new_values[TARGET].notna().to_numpy()
    errors = np.abs(result[column].to_numpy()[known] - new_values[TARGET].to_numpy()[known])
    assert np.median(errors) < 0.25 * new_values[TARGET].median()
    written = pd.read_csv(output)
    np.testing.assert_allclose(written[column], result[column])


def test_predict_and_evaluate_report_missing_runs(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run folder not found"):
        evaluate.evaluate(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="Run folder not found"):
        predict.predict(tmp_path / "absent", tmp_path / "new.csv")


def test_load_model_reports_a_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing trained model"):
        model.load_model(tmp_path / "model.keras")


def test_main_runs_from_a_config_file(monkeypatch, config, tmp_path):
    fakes.install(monkeypatch)
    path = tmp_path / "config.yaml"
    save_config(config, path)
    train.main(["--config", str(path)])
    run_dir = tmp_path / "outputs" / "baseline"
    evaluate.main(["--run-dir", str(run_dir)])
    assert (run_dir / "test_metrics.json").is_file()
