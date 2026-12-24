"""Synthetic data in the raw UCI Air Quality file format, written to a temporary folder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air_quality.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

UCI_COLUMNS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]
# Columns the real file writes with a decimal comma, with the number of decimals used.
COMMA_DECIMALS = {"CO(GT)": 1, "C6H6(GT)": 1, "T": 1, "RH": 1, "AH": 4}
TARGET = "C6H6(GT)"
# Row positions where the synthetic file carries the -200 marker.
MISSING_TARGET_ROWS = [5, 50, 51]
MISSING_CO_ROWS = [3, 100]


def make_uci_values(n_rows=240, seed=0):
    """Hourly synthetic readings, rounded as in the file, with NaN where a reading is missing."""
    rng = np.random.default_rng(seed)
    hours = np.arange(n_rows)
    traffic = 1.0 + 0.6 * np.sin(2 * np.pi * hours / 24) + 0.2 * rng.standard_normal(n_rows)
    benzene = np.round(np.exp(1.5 + 0.5 * traffic + 0.1 * rng.standard_normal(n_rows)), 1)
    temperature = np.round(
        15 + 8 * np.sin(2 * np.pi * hours / 24 + 1) + rng.normal(0, 1, n_rows), 1
    )
    values = pd.DataFrame(
        {
            "CO(GT)": np.round(0.2 * benzene + rng.normal(0, 0.3, n_rows) + 1, 1),
            "PT08.S1(CO)": np.round(900 + 40 * benzene + rng.normal(0, 60, n_rows)),
            "NMHC(GT)": np.round(20 * benzene + rng.normal(0, 15, n_rows) + 50),
            "C6H6(GT)": benzene,
            # A noise-free function of the target, like the channel the default config excludes.
            "PT08.S2(NMHC)": np.round(400 + 220 * np.sqrt(benzene)),
            "NOx(GT)": np.round(100 + 15 * benzene + rng.normal(0, 40, n_rows)),
            "PT08.S3(NOx)": np.round(1200 - 25 * benzene + rng.normal(0, 80, n_rows)),
            "NO2(GT)": np.round(80 + 4 * benzene + rng.normal(0, 20, n_rows)),
            "PT08.S4(NO2)": np.round(1100 + 45 * benzene + rng.normal(0, 90, n_rows)),
            "PT08.S5(O3)": np.round(700 + 50 * benzene + rng.normal(0, 120, n_rows)),
            "T": temperature,
            "RH": np.round(50 - 1.5 * (temperature - 15) + rng.normal(0, 4, n_rows), 1),
            "AH": np.round(0.8 + 0.02 * (temperature - 15) + rng.normal(0, 0.05, n_rows), 4),
        }
    )
    values.loc[[row for row in MISSING_TARGET_ROWS if row < n_rows], TARGET] = np.nan
    values.loc[[row for row in MISSING_CO_ROWS if row < n_rows], "CO(GT)"] = np.nan
    # The reference NMHC analyser is missing for most of the real file.
    values.loc[rng.random(n_rows) < 0.9, "NMHC(GT)"] = np.nan
    return values


def _format(column, value):
    if column in COMMA_DECIMALS:
        if np.isnan(value):
            return "-200,0"
        return f"{value:.{COMMA_DECIMALS[column]}f}".replace(".", ",")
    return "-200" if np.isnan(value) else str(int(value))


def write_uci_csv(path, values, start="2004-03-10 18:00:00", empty_rows=4):
    """Write readings the way AirQuality.csv does: ';' separator, decimal commas, -200 markers,
    two empty trailing columns and separator-only lines at the end."""
    timestamps = pd.date_range(start, periods=len(values), freq="h")
    lines = ["Date;Time;" + ";".join(UCI_COLUMNS) + ";;"]
    for stamp, (_, row) in zip(timestamps, values.iterrows()):
        cells = [stamp.strftime("%d/%m/%Y"), stamp.strftime("%H.%M.%S")]
        cells += [_format(column, row[column]) for column in UCI_COLUMNS]
        lines.append(";".join(cells) + ";;")
    lines += [";" * (len(UCI_COLUMNS) + 3)] * empty_rows
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return timestamps


@pytest.fixture
def uci_values():
    return make_uci_values()


@pytest.fixture
def uci_csv(tmp_path, uci_values):
    path = tmp_path / "AirQuality.csv"
    write_uci_csv(path, uci_values)
    return path


@pytest.fixture
def config(tmp_path, uci_csv):
    """The repository's default config, pointed at the synthetic file and a temporary run folder."""
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["files"] = [str(uci_csv)]
    config["training"]["output_dir"] = str(tmp_path / "outputs")
    return config
