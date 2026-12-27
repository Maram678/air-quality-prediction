"""Score a trained run on its held-out test split, next to naive baselines.

python -m air_quality.evaluate --run-dir outputs/uci_benzene/baseline
"""

import argparse
from pathlib import Path

import pandas as pd

from air_quality.config import load_config
from air_quality.data import STATION, TIMESTAMP, load_dataset, load_split
from air_quality.metrics import (
    mean_baseline,
    permutation_importance,
    persistence_baseline,
    regression_metrics,
)
from air_quality.model import load_model, predict_array
from air_quality.preprocessing import Preprocessor, build_arrays
from air_quality.train import CONFIG_FILE, MODEL_FILE, PREPROCESSOR_FILE, SPLIT_FILE
from air_quality.utils import write_json

PREDICTIONS_FILE = "test_predictions.csv"

def evaluate(run_dir, model=None, permutation_repeats=0):
    """Compute test metrics for a run folder and write them to ``test_metrics.json``.

    The row-level predictions in original units go to ``test_predictions.csv``.

    ``model`` is loaded from the run folder unless one is passed in.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"Run folder not found: {run_dir}. Run `python -m air_quality.train` first."
        )
    config = load_config(run_dir / CONFIG_FILE)
    target = config["data"]["target"]
    frame, _ = load_dataset(config["data"])
    split, method = load_split(run_dir / SPLIT_FILE, frame)
    preprocessor = Preprocessor.load(run_dir / PREPROCESSOR_FILE)
    arrays = build_arrays(frame, split, preprocessor)
    if model is None:
        model = load_model(run_dir / MODEL_FILE)

    y_test = arrays.raw_targets["test"]
    scaled_predictions = predict_array(model, arrays.features["test"])
    predictions = preprocessor.inverse_transform_target(scaled_predictions)

    test = {"model": regression_metrics(y_test, predictions)}
    if preprocessor.target_transformer_ is not None:
        # Same scale as the losses Keras prints, and as the numbers in the original notebook.
        test["model_on_transformed_target"] = regression_metrics(
            arrays.targets["test"], scaled_predictions
        )
    y_train = arrays.raw_targets["train"]
    test["baseline_train_mean"] = regression_metrics(y_test, mean_baseline(y_train, len(y_test)))
    test_rows = frame.iloc[split.test]
    predictions_table = pd.DataFrame(
        {
            TIMESTAMP: test_rows[TIMESTAMP].to_numpy(),
            STATION: test_rows[STATION].to_numpy(),
            "measured": y_test,
            "predicted": predictions,
        }
    )
    if method == "chronological":
        # "Previous value" only means something for a hold-out block that is in time order, so
        # this baseline is not reported for the shuffled split.
        previous = persistence_baseline(frame, target, fallback=float(y_train.mean()))
        test["baseline_persistence"] = regression_metrics(y_test, previous[split.test])
        predictions_table["previous_value"] = previous[split.test]
    # Row-level test predictions in original units, for plots and error analysis.
    predictions_table.to_csv(run_dir / PREDICTIONS_FILE, index=False)

    results = {
        "target": target,
        "split_method": method,
        "rows": {name: len(indices) for name, indices in split.as_dict().items()},
        "features": preprocessor.feature_names_,
        "test": test,
    }
    if permutation_repeats > 0:
        importances = permutation_importance(
            lambda features: predict_array(model, features),
            arrays.features["test"],
            arrays.targets["test"],
            n_repeats=permutation_repeats,
        )
        results["permutation_importance_mse_increase"] = dict(
            zip(preprocessor.feature_names_, (float(value) for value in importances))
        )

    write_json(run_dir / "test_metrics.json", results)
    print(f"Test split ({method}), {len(y_test)} rows, target {target}")
    print("Original units, except model_on_transformed_target (scale the network is trained on)")
    for name, metrics in test.items():
        print(
            f"{name:<28} MAE {metrics['mae']:.4f}  RMSE {metrics['rmse']:.4f}  "
            f"R2 {metrics['r2']:.4f}"
        )
    return results


def parse_args(argv=None):
    """Parse the command-line arguments of the evaluation entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", required=True, help="folder written by air_quality.train")
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=0,
        help="shuffles per feature for permutation importance on the test split (0 skips it)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point for `python -m air_quality.evaluate`."""
    args = parse_args(argv)
    evaluate(args.run_dir, permutation_repeats=args.permutation_repeats)


if __name__ == "__main__":
    main()
