"""Reading and cleaning the raw file format, and the two split protocols."""

import numpy as np
import pandas as pd
import pytest
from conftest import (
    MISSING_CO_ROWS,
    MISSING_TARGET_ROWS,
    REPO_ROOT,
    TARGET,
    UCI_COLUMNS,
    write_uci_csv,
)

from air_quality.config import load_config
from air_quality.data import (
    STATION,
    TIMESTAMP,
    candidate_features,
    chronological_split,
    load_dataset,
    load_split,
    make_split,
    random_split,
    read_raw_csv,
    save_split,
    summarize,
)


def test_raw_file_is_parsed_to_floats_with_nan_for_markers(config, uci_csv, uci_values):
    frame = read_raw_csv(uci_csv, config["data"])

    # Separator-only lines and the two empty trailing columns are gone.
    assert len(frame) == len(uci_values)
    assert list(frame.columns) == [TIMESTAMP, *UCI_COLUMNS]
    # Decimal commas are read as decimals, and every -200 marker became NaN.
    assert all(frame[column].dtype == np.float64 for column in UCI_COLUMNS)
    np.testing.assert_allclose(frame[UCI_COLUMNS].to_numpy(), uci_values.to_numpy(), equal_nan=True)
    assert not (frame[UCI_COLUMNS] == -200).any().any()
    assert frame[TARGET].isna().sum() == len(MISSING_TARGET_ROWS)
    assert frame["CO(GT)"].isna().sum() == len(MISSING_CO_ROWS)


def test_timestamps_are_parsed_day_first(config, uci_csv):
    frame = read_raw_csv(uci_csv, config["data"])
    # The file says 10/03/2004 18.00.00, which is 10 March, not 3 October.
    assert frame[TIMESTAMP].iloc[0] == pd.Timestamp("2004-03-10 18:00:00")
    assert frame[TIMESTAMP].diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_markers_are_kept_when_no_marker_is_configured(config, uci_csv):
    frame = read_raw_csv(uci_csv, {**config["data"], "missing_marker": None})
    assert (frame[TARGET] == -200).sum() == len(MISSING_TARGET_ROWS)


def test_load_dataset_drops_only_rows_without_target(config, uci_values):
    frame, report = load_dataset(config["data"])

    assert report == {
        "rows_read": len(uci_values),
        "duplicate_timestamps_dropped": 0,
        "rows_without_target_dropped": len(MISSING_TARGET_ROWS),
        "rows": len(uci_values) - len(MISSING_TARGET_ROWS),
    }
    assert frame[TARGET].notna().all()
    # Missing feature values are left for the imputer instead of dropping the row.
    assert frame["CO(GT)"].isna().sum() == len(MISSING_CO_ROWS)
    assert frame[TIMESTAMP].is_monotonic_increasing
    assert frame[STATION].unique().tolist() == ["AirQuality"]


def test_load_dataset_sorts_and_drops_repeated_timestamps(tmp_path, config, uci_values):
    # Two files that overlap by 40 hours, given out of time order.
    late, early = tmp_path / "late.csv", tmp_path / "AirQuality.csv"
    write_uci_csv(late, uci_values.iloc[200:], start="2004-03-19 02:00:00")
    write_uci_csv(early, uci_values, start="2004-03-10 18:00:00")
    merged = tmp_path / "merged.csv"
    lines = late.read_text().splitlines()[:-4] + early.read_text().splitlines()[1:]
    merged.write_text("\n".join(lines) + "\n")

    frame, report = load_dataset({**config["data"], "files": [str(merged)]})

    assert report["rows_read"] == len(uci_values) + 40
    assert report["duplicate_timestamps_dropped"] == 40
    assert frame[TIMESTAMP].is_monotonic_increasing
    assert frame[TIMESTAMP].is_unique


def test_several_files_become_stations(tmp_path, config, uci_values):
    paths = []
    for name in ("north", "south"):
        paths.append(tmp_path / f"{name}.csv")
        write_uci_csv(paths[-1], uci_values.iloc[:30])
    frame, _ = load_dataset({**config["data"], "files": [str(path) for path in paths]})

    assert sorted(frame[STATION].unique()) == ["north", "south"]
    assert not frame.duplicated(subset=[STATION, TIMESTAMP]).any()
    assert frame[TIMESTAMP].is_monotonic_increasing


def test_prediction_input_may_lack_the_target(tmp_path, config, uci_values):
    path = tmp_path / "new.csv"
    write_uci_csv(path, uci_values.iloc[:20])
    text = path.read_text().replace(";C6H6(GT)", ";benzene_reference")
    path.write_text(text)

    data_config = {**config["data"], "files": [str(path)]}
    frame, report = load_dataset(data_config, require_target=False)
    assert len(frame) == 20 and "rows_without_target_dropped" not in report
    with pytest.raises(KeyError, match="Target column"):
        load_dataset(data_config)


def test_missing_file_and_bad_timestamp_format_give_clear_errors(tmp_path, config, uci_csv):
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        load_dataset({**config["data"], "files": [str(tmp_path / "absent.csv")]})
    with pytest.raises(ValueError, match="timestamp_format"):
        read_raw_csv(uci_csv, {**config["data"], "timestamp_format": "%Y-%m-%d %H:%M"})
    with pytest.raises(KeyError, match="Timestamp columns"):
        read_raw_csv(uci_csv, {**config["data"], "timestamp_columns": ["When"]})


def test_tabriz_files_parse_month_first_with_minus_9999_as_missing(tmp_path):
    # Layout of the tapds station files: month-first times, decimal points, -9999 for missing.
    path = tmp_path / "Abrasan.csv"
    path.write_text(
        "Time;air_temperature;dewpoint;wind_direction_corr;wind_speed;relative_pressure;"
        "PM10;PM2.5\n"
        "02/19/2017 10:30;-9999;-9999;-9999;-9999;-9999;77.96;46.47\n"
        "02/19/2017 11:00;1.5;-3.2;120.4;0.8;851.2;-9999;-9999\n"
        "02/19/2017 12:00;2.1;-3.0;118.0;1.1;851.0;20.5;12.25\n",
        encoding="utf-8",
    )
    tapds = load_config(REPO_ROOT / "configs" / "tapds.yaml")
    frame, report = load_dataset({**tapds["data"], "files": [str(path)]})

    assert report["rows_without_target_dropped"] == 1
    assert frame[TIMESTAMP].tolist() == [
        pd.Timestamp("2017-02-19 10:30"),
        pd.Timestamp("2017-02-19 12:00"),
    ]
    assert frame[STATION].unique().tolist() == ["Abrasan"]
    assert not (frame.drop(columns=[TIMESTAMP, STATION]) == -9999).any().any()
    assert frame["air_temperature"].isna().tolist() == [True, False]
    assert frame["PM2.5"].tolist() == [46.47, 12.25]


def test_candidate_features_exclude_target_and_bookkeeping_columns(config):
    frame, _ = load_dataset(config["data"])
    features = candidate_features(frame, TARGET, exclude=["PT08.S2(NMHC)"])
    assert TARGET not in features and "PT08.S2(NMHC)" not in features
    assert TIMESTAMP not in features and STATION not in features
    assert len(features) == len(UCI_COLUMNS) - 2


def test_chronological_split_keeps_order_and_does_not_overlap(config):
    frame, _ = load_dataset(config["data"])
    split = chronological_split(frame[TIMESTAMP], test_fraction=0.2, val_fraction=0.2)
    stamps = frame[TIMESTAMP]

    together = np.concatenate([split.train, split.val, split.test])
    np.testing.assert_array_equal(together, np.arange(len(frame)))
    assert stamps.iloc[split.train].max() < stamps.iloc[split.val].min()
    assert stamps.iloc[split.val].max() < stamps.iloc[split.test].min()
    for indices in (split.train, split.val, split.test):
        assert stamps.iloc[indices].is_monotonic_increasing
    # 20% of all rows for testing, then 20% of the remainder for validation.
    assert len(split.test) == round(0.2 * len(frame))
    assert len(split.val) == round(0.2 * (len(frame) - len(split.test)))


def test_chronological_split_never_cuts_through_one_timestamp():
    # Three stations report at each of 20 hours; a cut inside an hour would leak that hour.
    stamps = pd.Series(np.repeat(pd.date_range("2024-01-01", periods=20, freq="h"), 3))
    split = chronological_split(stamps, test_fraction=0.25, val_fraction=0.3)

    assert len(split.train) % 3 == 0 and len(split.val) % 3 == 0 and len(split.test) % 3 == 0
    assert stamps.iloc[split.train].max() < stamps.iloc[split.val].min()
    assert stamps.iloc[split.val].max() < stamps.iloc[split.test].min()


def test_chronological_split_rejects_unsorted_rows_and_empty_blocks():
    stamps = pd.Series(pd.date_range("2024-01-01", periods=10, freq="h"))
    with pytest.raises(ValueError, match="sorted by timestamp"):
        chronological_split(stamps.iloc[::-1], 0.2, 0.2)
    with pytest.raises(ValueError, match="split is empty"):
        chronological_split(stamps.iloc[:2], 0.5, 0.01)


def test_random_split_is_disjoint_complete_and_seeded():
    split = random_split(200, test_fraction=0.2, val_fraction=0.2, random_state=6)
    again = random_split(200, test_fraction=0.2, val_fraction=0.2, random_state=6)
    other = random_split(200, test_fraction=0.2, val_fraction=0.2, random_state=7)

    together = np.concatenate([split.train, split.val, split.test])
    assert sorted(together) == list(range(200))
    assert (len(split.train), len(split.val), len(split.test)) == (128, 32, 40)
    np.testing.assert_array_equal(split.test, again.test)
    assert not np.array_equal(split.test, other.test)
    # Shuffled: test rows are spread over the whole period instead of forming the last block.
    assert split.test.min() < 100 < split.test.max()


def test_make_split_follows_the_config(config):
    frame, _ = load_dataset(config["data"])
    chronological = make_split(frame, config["split"])
    shuffled = make_split(frame, {**config["split"], "method": "random"})
    assert chronological.test[0] == len(frame) - len(chronological.test)
    assert not np.array_equal(np.sort(shuffled.test), chronological.test)


def test_saved_split_round_trips_and_detects_changed_data(tmp_path, config):
    frame, _ = load_dataset(config["data"])
    split = make_split(frame, config["split"])
    path = tmp_path / "split.json"
    save_split(path, split, frame, "chronological")

    loaded, method = load_split(path, frame)
    assert method == "chronological"
    for name, indices in split.as_dict().items():
        np.testing.assert_array_equal(loaded.as_dict()[name], indices)

    with pytest.raises(ValueError, match="no longer matches"):
        load_split(path, frame.iloc[:-1])
    shifted = frame.assign(**{TIMESTAMP: frame[TIMESTAMP] + pd.Timedelta(days=1)})
    with pytest.raises(ValueError, match="no longer matches"):
        load_split(path, shifted)
    with pytest.raises(FileNotFoundError, match="saved split"):
        load_split(tmp_path / "absent.json", frame)


def test_summary_reports_missing_share_and_correlation_on_training_rows(config, capsys):
    table = summarize(config)

    assert table.loc["NMHC(GT)", "missing_share"] > 0.5
    # The synthetic PT08.S2(NMHC) is a monotone function of the target.
    assert table.loc["PT08.S2(NMHC)", "spearman_with_target"] > 0.99
    assert "test:" in capsys.readouterr().out
