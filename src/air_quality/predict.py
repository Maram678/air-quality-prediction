"""Predict the target for the rows of a new CSV in the same raw format as the training data.

python -m air_quality.predict --run-dir outputs/uci_benzene/baseline --input new.csv
"""

import argparse
from pathlib import Path

from air_quality.config import load_config
from air_quality.data import STATION, TIMESTAMP, load_dataset
from air_quality.model import load_model, predict_array
from air_quality.preprocessing import Preprocessor
from air_quality.train import CONFIG_FILE, MODEL_FILE, PREPROCESSOR_FILE


def predict(run_dir, input_path, output_path=None, model=None):
    """Return a frame with one prediction per input row, in the original units of the target.

    The input is cleaned like the training data and transformed with the preprocessor fitted on the
    training split; missing feature values are filled with the training medians. A target column in
    the input is ignored.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"Run folder not found: {run_dir}. Run `python -m air_quality.train` first."
        )
    config = load_config(run_dir / CONFIG_FILE)
    data_config = {**config["data"], "files": [str(input_path)]}
    frame, _ = load_dataset(data_config, require_target=False)
    preprocessor = Preprocessor.load(run_dir / PREPROCESSOR_FILE)
    features = preprocessor.transform_features(frame)
    if model is None:
        model = load_model(run_dir / MODEL_FILE)

    result = frame[[TIMESTAMP, STATION]].copy()
    result[f"predicted_{preprocessor.target}"] = preprocessor.inverse_transform_target(
        predict_array(model, features)
    )
    if output_path is not None:
        result.to_csv(output_path, index=False)
        print(f"Wrote {len(result)} predictions to {output_path}")
    return result


def parse_args(argv=None):
    """Parse the command-line arguments of the prediction entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", required=True, help="folder written by air_quality.train")
    parser.add_argument("--input", required=True, help="CSV in the raw format of the training data")
    parser.add_argument("--output", default="predictions.csv", help="where to write predictions")
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point for `python -m air_quality.predict`."""
    args = parse_args(argv)
    predict(args.run_dir, args.input, args.output)


if __name__ == "__main__":
    main()
