"""Draw the README figures from the result files under results/.

python scripts/plot_results.py

Needs matplotlib, pandas and numpy. For the scatter, time-series and importance figures the run of
each dataset is chosen by its validation RMSE (val_metrics.json), never by a test score.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

# (results folder, run, label) per dataset, in the order the README tables use.
DATASETS = {
    "uci": {
        "title": "UCI Air Quality, benzene C6H6(GT)",
        "unit": "µg/m³",
        "runs": [
            ("uci_benzene", "baseline", "Fixed network"),
            ("uci_benzene", "tuned", "Hyperband, documented budget"),
            ("uci_benzene_longer_search", "tuned", "Hyperband, larger budget"),
        ],
        "window_days": 14,
        "station": None,
    },
    "tapds": {
        "title": "Tabriz, PM2.5 from weather readings",
        "unit": "µg/m³",
        "runs": [
            ("tapds_pm25", "baseline", "Reference network, 2 epochs"),
            ("tapds_pm25", "tuned", "Hyperband, documented budget"),
            ("tapds_pm25_longer_training", "baseline", "Reference network, up to 100 epochs"),
            ("tapds_pm25_longer_training", "tuned", "Hyperband, larger budget"),
        ],
        "window_days": 14,
        "station": "Bashumal",
    },
}
MODEL_COLOR = "#257de0"
MEAN_COLOR = "#9c9c9c"
PREVIOUS_COLOR = "#f47230"
TEXT = "#191919"
MUTED = "#666666"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.dpi": 110,
    }
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def available_runs(spec):
    """Runs of a dataset whose result files exist, with their metrics loaded."""
    runs = []
    for folder, run, label in spec["runs"]:
        run_dir = RESULTS / folder / run
        if (run_dir / "test_metrics.json").is_file():
            runs.append(
                {
                    "dir": run_dir,
                    "label": label,
                    "test": read_json(run_dir / "test_metrics.json"),
                    "val": read_json(run_dir / "val_metrics.json"),
                }
            )
    return runs


def selected_run(runs):
    """The run with the lowest validation RMSE."""
    return min(runs, key=lambda run: run["val"]["rmse"])


def plot_bars(all_runs):
    """Test MAE and RMSE of every network run next to the two baselines."""
    fig, axes = plt.subplots(1, len(all_runs), figsize=(10, 4.2))
    for ax, (key, runs) in zip(axes, all_runs.items()):
        spec = DATASETS[key]
        test = runs[0]["test"]["test"]
        rows = [(run["label"], run["test"]["test"]["model"], MODEL_COLOR) for run in runs]
        rows.append(("Baseline: training mean", test["baseline_train_mean"], MEAN_COLOR))
        rows.append(("Baseline: previous value", test["baseline_persistence"], PREVIOUS_COLOR))
        labels = [row[0] for row in rows]
        y = np.arange(len(rows))
        height = 0.38
        mae = [row[1]["mae"] for row in rows]
        rmse = [row[1]["rmse"] for row in rows]
        colors = [row[2] for row in rows]
        ax.barh(y - height / 2, mae, height, color=colors, edgecolor="white", linewidth=1)
        ax.barh(
            y + height / 2, rmse, height, color=colors, alpha=0.45, edgecolor="white", linewidth=1
        )
        for position, (m, r) in enumerate(zip(mae, rmse)):
            ax.text(m, position - height / 2, f" {m:.2f}", va="center", fontsize=8, color=TEXT)
            ax.text(r, position + height / 2, f" {r:.2f}", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Test error ({spec['unit']})")
        ax.set_title(spec["title"], fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(rmse) * 1.18)
    fig.text(0.01, 0.01, "Solid bar: MAE. Light bar: RMSE.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "test_error_vs_baselines.png")
    plt.close(fig)


def plot_scatter(selected):
    fig, axes = plt.subplots(1, len(selected), figsize=(10, 4.4))
    for ax, (key, run) in zip(axes, selected.items()):
        spec = DATASETS[key]
        table = pd.read_csv(run["dir"] / "test_predictions.csv")
        metrics = run["test"]["test"]["model"]
        ax.scatter(
            table["measured"], table["predicted"], s=5, alpha=0.25, color=MODEL_COLOR, linewidths=0
        )
        top = float(max(table["measured"].max(), table["predicted"].max())) * 1.03
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--", label="y = x")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Measured ({spec['unit']})")
        ax.set_ylabel(f"Predicted ({spec['unit']})")
        ax.set_title(f"{spec['title']}\n{run['label']}", fontsize=10, color=TEXT, loc="left")
        ax.text(
            0.03,
            0.97,
            f"{len(table)} test hours\nMAE {metrics['mae']:.2f}, R2 {metrics['r2']:.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            color=TEXT,
        )
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "predicted_vs_measured.png")
    plt.close(fig)


def plot_time_series(selected):
    fig, axes = plt.subplots(len(selected), 1, figsize=(10, 5.6))
    for ax, (key, run) in zip(axes, selected.items()):
        spec = DATASETS[key]
        table = pd.read_csv(run["dir"] / "test_predictions.csv", parse_dates=["timestamp"])
        if spec["station"]:
            table = table[table["station"] == spec["station"]]
        start = table["timestamp"].min()
        window = table[table["timestamp"] < start + pd.Timedelta(days=spec["window_days"])]
        # Re-index on the hourly grid so missing hours show as gaps, not straight lines.
        window = window.set_index("timestamp").asfreq("h")
        ax.plot(window.index, window["measured"], color=TEXT, linewidth=1.2, label="Measured")
        ax.plot(
            window.index, window["predicted"], color=MODEL_COLOR, linewidth=1.2, label="Predicted"
        )
        where = f", station {spec['station']}" if spec["station"] else ""
        ax.set_title(
            f"{spec['title']}{where}: first {spec['window_days']} days of the test block "
            f"({run['label']})",
            fontsize=10,
            color=TEXT,
            loc="left",
        )
        ax.set_ylabel(spec["unit"])
        ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "test_period_time_series.png")
    plt.close(fig)


def plot_importance(selected):
    fig, axes = plt.subplots(1, len(selected), figsize=(10, 3.8))
    for ax, (key, run) in zip(axes, selected.items()):
        spec = DATASETS[key]
        importance = pd.Series(run["test"]["permutation_importance_mse_increase"]).sort_values()
        ax.barh(importance.index, importance.to_numpy(), color=MODEL_COLOR, height=0.6)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("Increase in test MSE when shuffled\n(transformed target scale, 10 repeats)")
        ax.set_title(f"{spec['title']}\n{run['label']}", fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "permutation_importance.png")
    plt.close(fig)


def write_error_summary(all_runs):
    """Mean signed error (predicted minus measured) per run, from the row-level predictions."""
    summary = {}
    for runs in all_runs.values():
        for run in runs:
            table = pd.read_csv(run["dir"] / "test_predictions.csv")
            error = table["predicted"] - table["measured"]
            summary[str(run["dir"].relative_to(RESULTS).as_posix())] = {
                "test_rows": len(table),
                "mean_signed_error": round(float(error.mean()), 4),
                "share_overestimated": round(float((error > 0).mean()), 4),
            }
    path = RESULTS / "test_error_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    ASSETS.mkdir(exist_ok=True)
    all_runs = {key: available_runs(spec) for key, spec in DATASETS.items()}
    write_error_summary(all_runs)
    selected = {key: selected_run(runs) for key, runs in all_runs.items()}
    for key, run in selected.items():
        print(f"{key}: plots use {run['dir'].relative_to(ROOT)} (lowest validation RMSE)")
    plot_bars(all_runs)
    plot_scatter(selected)
    plot_time_series(selected)
    plot_importance(selected)


if __name__ == "__main__":
    main()
