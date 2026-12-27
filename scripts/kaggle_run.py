"""Run the tests and the documented commands in a Kaggle CPU notebook and collect the result files.

Pushed as a Kaggle script kernel with the datasets fedesoriano/air-quality-data-set and
sabermalek/tapds attached. It clones this repository, installs it, runs the full test suite
(including the TensorFlow smoke tests), links the data into data/, runs each config below and
copies the small result files (no data, no weights) to /kaggle/working/results.

CONFIGS lists (config file, runs), where runs names "baseline" (fixed network) and/or "tuned"
(Hyperband search). Set AQ_RUNSET=improvements to run the training-side improvement configs.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

REPO_URL = "https://github.com/Maram678/air-quality-prediction"
BRANCH = os.environ.get("AQ_BRANCH", "results-update")
RUNSETS = {
    # The documented commands of the README.
    "documented": [
        ("configs/default.yaml", ["baseline", "tuned"]),
        ("configs/tapds.yaml", ["baseline", "tuned"]),
    ],
    # Training-side changes only: longer training and a larger Hyperband budget.
    "improvements": [
        ("configs/default_longer_search.yaml", ["tuned"]),
        ("configs/tapds_longer_training.yaml", ["baseline", "tuned"]),
    ],
}
CONFIGS = RUNSETS[os.environ.get("AQ_RUNSET", "documented")]
RUN_TESTS = True
PERMUTATION_REPEATS = 10

WORK = Path("/kaggle/working")
REPO = WORK / "air-quality-prediction"
RESULTS = WORK / "results"
LOGS = RESULTS / "logs"
KEEP_SUFFIXES = {".json", ".yaml", ".csv"}
commands_run = []


def run(command, log_name, cwd=REPO, check=True):
    """Run a shell command, stream its output to the notebook log and to a log file."""
    print(f"\n$ {command}", flush=True)
    started = time.time()
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / log_name).open("a", encoding="utf-8") as log:
        log.write(f"$ {command}\n")
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = process.wait()
    seconds = round(time.time() - started, 1)
    commands_run.append({"command": command, "exit_code": code, "seconds": seconds})
    print(f"[exit {code}, {seconds} s]", flush=True)
    if check and code != 0:
        raise RuntimeError(f"Command failed with exit code {code}: {command}")
    return code


def find_input(name):
    """Locate a file or folder under /kaggle/input, wherever Kaggle mounted the dataset."""
    for path in sorted(Path("/kaggle/input").rglob(name)):
        return path
    raise FileNotFoundError(f"{name} not found under /kaggle/input")


def collect(output_dir):
    """Copy the small files of every run folder below output_dir into results/."""
    source = REPO / output_dir
    if not source.is_dir():
        return
    for run_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        target = RESULTS / Path(output_dir).name / run_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for file in run_dir.iterdir():
            if file.is_file() and file.suffix in KEEP_SUFFIXES:
                shutil.copy2(file, target / file.name)


def run_config(config, runs):
    """Data summary, training (and Hyperband search) and evaluation for one config file."""
    name = Path(config).stem
    run(f"python -m air_quality.data --config {config}", f"data_summary_{name}.log")
    output_dir = yaml.safe_load((REPO / config).read_text())["training"]["output_dir"]
    try:
        for run_name in runs:
            flag = " --tune" if run_name == "tuned" else ""
            run(f"python -m air_quality.train --config {config}{flag}", f"train_{name}.log")
            run(
                f"python -m air_quality.evaluate --run-dir {output_dir}/{run_name} "
                f"--permutation-repeats {PERMUTATION_REPEATS}",
                f"evaluate_{name}.log",
            )
    finally:
        collect(output_dir)


def write_data_checks():
    """Facts about the raw files that the README relies on, computed from the raw CSVs."""
    checks = {}
    uci = pd.read_csv(REPO / "data" / "AirQuality.csv", sep=";", decimal=",")
    uci = uci.dropna(how="all", axis=1).dropna(how="all")
    checks["uci_rows_with_data"] = len(uci)
    checks["uci_target_marker_rows"] = int((uci["C6H6(GT)"] == -200).sum())
    tabriz = {}
    for file in sorted((REPO / "data" / "TabrizPollution").glob("*.csv")):
        raw = pd.read_csv(file, sep=";")
        marked = raw == -9999
        clean = raw.drop(columns=["Time"]).mask(marked.drop(columns=["Time"]))
        tabriz[file.stem] = {
            "rows": len(raw),
            "first_time": raw["Time"].iloc[0],
            "last_time": raw["Time"].iloc[-1],
            "share_minus_9999": {k: round(float(v), 4) for k, v in marked.mean().items()},
            "rows_pm10_and_pm25_both_minus_9999": int((marked["PM10"] & marked["PM2.5"]).sum()),
            "rows_exactly_one_of_pm10_pm25_minus_9999": int(
                (marked["PM10"] ^ marked["PM2.5"]).sum()
            ),
            "pearson_pm10_pm25_after_masking": round(
                float(clean["PM10"].corr(clean["PM2.5"])), 4
            ),
            "pearson_pm10_pm25_raw_with_markers": round(float(raw["PM10"].corr(raw["PM2.5"])), 4),
        }
    checks["tabriz"] = tabriz
    (RESULTS / "data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2), flush=True)


def main():
    started = datetime.now(timezone.utc)
    RESULTS.mkdir(parents=True, exist_ok=True)
    run(f"git clone -b {BRANCH} {REPO_URL} {REPO}", "setup.log", cwd=WORK)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    run('pip install -q -e ".[train,dev]"', "setup.log")
    run(
        "python -c \"import sys, numpy, pandas, sklearn, tensorflow, keras, keras_tuner; "
        "print('python', sys.version); "
        "[print(m.__name__, m.__version__) for m in (numpy, pandas, sklearn, tensorflow, keras, "
        "keras_tuner)]\"",
        "environment.log",
    )
    run("nproc; free -g; lscpu | grep 'Model name'", "environment.log", check=False)

    if RUN_TESTS:
        run("ruff check .", "tests.log", check=False)
        run("python -m pytest -q -rs", "tests.log", check=False)

    data = REPO / "data"
    data.mkdir(exist_ok=True)
    (data / "AirQuality.csv").symlink_to(find_input("AirQuality.csv"))
    (data / "TabrizPollution").symlink_to(find_input("TabrizPollution"))

    write_data_checks()
    for config, runs in CONFIGS:
        try:
            run_config(config, runs)
        except RuntimeError as error:  # keep going so the other configs still produce results
            print("FAILED:", error, flush=True)

    info = {
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository": REPO_URL,
        "branch": BRANCH,
        "runset": os.environ.get("AQ_RUNSET", "documented"),
        "commit": commit,
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "accelerator": "none (Kaggle CPU notebook)",
        "commands": commands_run,
    }
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.rmtree(REPO, ignore_errors=True)
    print("Done. Results in", RESULTS)


if __name__ == "__main__":
    main()
