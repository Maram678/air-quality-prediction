"""Load, clean and split the raw CSV files.

Print a summary of the cleaned data: python -m air_quality.data --config configs/default.yaml
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from air_quality.config import load_config
from air_quality.utils import read_json, write_json

TIMESTAMP = "timestamp"
STATION = "station"
SPLIT_NAMES = ("train", "val", "test")


def read_raw_csv(path, data_config):
    """Read one raw CSV into a parsed timestamp column plus float columns with NaN for missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Data file not found: {path}. Download the dataset and point data.files at it."
        )
    decimal = data_config["decimal"]
    frame = pd.read_csv(path, sep=data_config["separator"], decimal=decimal)

    # The UCI export ends every line with ";;", which pandas reads as empty unnamed columns, and
    # ends the file with lines that hold only separators.
    empty_unnamed = [
        column
        for column in frame.columns
        if str(column).startswith("Unnamed") and frame[column].isna().all()
    ]
    frame = frame.drop(columns=empty_unnamed).dropna(how="all")

    timestamp_columns = list(data_config["timestamp_columns"])
    absent = [column for column in timestamp_columns if column not in frame.columns]
    if absent:
        raise KeyError(
            f"Timestamp columns {absent} not found in {path}. Columns: {list(frame.columns)}"
        )
    text = frame[timestamp_columns[0]].astype(str)
    for column in timestamp_columns[1:]:
        text = text + " " + frame[column].astype(str)
    timestamp_format = data_config["timestamp_format"]
    try:
        timestamps = pd.to_datetime(text, format=timestamp_format)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Could not parse timestamps in {path} with format {timestamp_format!r} "
            f"(first value: {text.iloc[0]!r}). Set data.timestamp_format in the config."
        ) from error

    values = frame.drop(columns=timestamp_columns)
    numeric = {}
    for column in values.columns:
        series = values[column]
        if not pd.api.types.is_numeric_dtype(series):
            # A column that mixes numbers and text is left as strings by read_csv.
            series = series.astype(str).str.replace(decimal, ".", regex=False)
        numeric[column] = pd.to_numeric(series, errors="coerce").astype("float64")
    values = pd.DataFrame(numeric, index=frame.index)

    marker = data_config["missing_marker"]
    if marker is not None:
        values = values.mask(values == marker)
    values.insert(0, TIMESTAMP, timestamps)
    return values


def load_dataset(data_config, require_target=True):
    """Load every configured file and return (clean frame sorted by time, cleaning report).

    Rows are dropped only when the timestamp repeats within a station or, if ``require_target``
    is set, when the target is missing. Missing feature values stay as NaN for the imputer.
    """
    frames = []
    for file in data_config["files"]:
        frame = read_raw_csv(file, data_config)
        # Several files are several monitoring stations; the label keeps their series apart.
        frame.insert(1, STATION, Path(file).stem)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    report = {"rows_read": len(frame)}

    target = data_config["target"]
    if require_target and target not in frame.columns:
        raise KeyError(f"Target column {target!r} not found. Columns: {list(frame.columns)}")

    deduplicated = frame.drop_duplicates(subset=[STATION, TIMESTAMP], keep="first")
    report["duplicate_timestamps_dropped"] = len(frame) - len(deduplicated)
    frame = deduplicated
    if require_target:
        with_target = frame.dropna(subset=[target])
        report["rows_without_target_dropped"] = len(frame) - len(with_target)
        frame = with_target
    if frame.empty:
        raise ValueError("No usable rows are left after cleaning.")

    frame = frame.sort_values([TIMESTAMP, STATION], kind="stable").reset_index(drop=True)
    report["rows"] = len(frame)
    return frame, report


def candidate_features(frame, target, exclude=()):
    """Numeric columns that may be used as model inputs, in file order."""
    skipped = {TIMESTAMP, STATION, target, *exclude}
    return [
        column
        for column in frame.columns
        if column not in skipped and pd.api.types.is_numeric_dtype(frame[column])
    ]


@dataclass
class Split:
    """Row positions of the training, validation and test rows in the cleaned frame."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def as_dict(self):
        """Return the three index arrays keyed by split name."""
        return {"train": self.train, "val": self.val, "test": self.test}


def chronological_split(timestamps, test_fraction, val_fraction):
    """Split time-ordered rows into past (train), middle (validation) and latest (test) blocks.

    ``val_fraction`` is a share of the rows that are not in the test block. Rows that share a
    timestamp (several stations) always land in the same block, so no block overlaps another in time.
    """
    values = pd.DatetimeIndex(timestamps).asi8
    if np.any(np.diff(values) < 0):
        raise ValueError("Rows must be sorted by timestamp before a chronological split.")
    n_rows = len(values)

    def boundary(position):
        position = min(max(int(position), 0), n_rows - 1)
        return int(np.searchsorted(values, values[position], side="left"))

    test_start = boundary(n_rows - round(n_rows * test_fraction))
    val_start = boundary(test_start - round(test_start * val_fraction))
    split = Split(
        train=np.arange(0, val_start),
        val=np.arange(val_start, test_start),
        test=np.arange(test_start, n_rows),
    )
    _require_non_empty(split)
    return split


def random_split(n_rows, test_fraction, val_fraction, random_state):
    """Shuffled split as in the original notebook: test rows first, then validation from the rest.

    The validation rows are the last ``val_fraction`` of the shuffled training rows, which is what
    Keras ``validation_split`` does.
    """
    train, test = train_test_split(
        np.arange(n_rows), test_size=test_fraction, random_state=random_state, shuffle=True
    )
    n_val = round(len(train) * val_fraction)
    split = Split(train=train[: len(train) - n_val], val=train[len(train) - n_val :], test=test)
    _require_non_empty(split)
    return split


def _require_non_empty(split):
    for name, indices in split.as_dict().items():
        if len(indices) == 0:
            raise ValueError(f"The {name} split is empty; use more rows or other fractions.")


def make_split(frame, split_config):
    """Build the split named in the config for a cleaned frame."""
    if split_config["method"] == "chronological":
        return chronological_split(
            frame[TIMESTAMP], split_config["test_fraction"], split_config["val_fraction"]
        )
    return random_split(
        len(frame),
        split_config["test_fraction"],
        split_config["val_fraction"],
        split_config["random_state"],
    )


def _time_range(frame, indices):
    stamps = frame[TIMESTAMP].iloc[indices]
    return [stamps.min().isoformat(), stamps.max().isoformat()]


def save_split(path, split, frame, method):
    """Store the split so evaluation uses exactly the rows that were held out."""
    payload = {"method": method, "n_rows": len(frame), "indices": {}, "time_range": {}}
    for name, indices in split.as_dict().items():
        payload["indices"][name] = [int(index) for index in indices]
        payload["time_range"][name] = _time_range(frame, indices)
    write_json(path, payload)


def load_split(path, frame):
    """Load a saved split and check that it still describes the given cleaned frame."""
    payload = read_json(path, description="saved split")
    split = Split(**{name: np.asarray(payload["indices"][name], dtype=int) for name in SPLIT_NAMES})
    stale = payload["n_rows"] != len(frame) or any(
        _time_range(frame, indices) != payload["time_range"][name]
        for name, indices in split.as_dict().items()
    )
    if stale:
        raise ValueError(
            f"The data no longer matches the split saved in {path} "
            f"(saved for {payload['n_rows']} rows, found {len(frame)}). Train again on this data."
        )
    return split, payload["method"]


def summarize(config):
    """Print row counts, split date ranges, missing shares and target correlations."""
    data_config = config["data"]
    frame, report = load_dataset(data_config)
    split = make_split(frame, config["split"])
    print("Cleaning:", report)
    for name, indices in split.as_dict().items():
        start, end = _time_range(frame, indices)
        print(f"{name:>5}: {len(indices):6d} rows  {start} to {end}")

    # Statistics come from the training rows only, like everything else that informs modelling.
    train = frame.iloc[split.train]
    target = data_config["target"]
    features = candidate_features(train, target)
    table = pd.DataFrame(
        {
            "missing_share": train[features].isna().mean(),
            "spearman_with_target": train[features].corrwith(train[target], method="spearman"),
        }
    )
    print(f"\nTraining split, target {target}:")
    print(table.round(4).to_string())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml")
    summarize(load_config(parser.parse_args().config))
