# Air Quality Prediction with a Dense Neural Network

A dense neural network (Keras) that estimates an air pollutant concentration from the other readings of a monitoring station: benzene, `C6H6(GT)`, on the UCI Air Quality dataset, and PM2.5 on a second dataset from Tabriz. The repository turns two of my Kaggle notebooks into a package with data cleaning, a leak-free preprocessing pipeline, training, Hyperband tuning, evaluation against naive baselines and a prediction command.

**Status:** the corrected protocol (chronological split, training-only preprocessing, validation-only tuning) was run on both datasets on 2026-12-27 in a Kaggle CPU notebook. On the latest 20% of the UCI period (1,798 hours, January to April 2005) the fixed network estimates benzene with a test MAE of 2.03 µg/m³ (R2 0.79) and the Hyperband-tuned network with 1.88 µg/m³ (R2 0.84), against 2.29 µg/m³ for repeating the previous measured value and 6.07 µg/m³ for the training mean. A larger Hyperband budget brings the tuned network to 1.75 µg/m³ (R2 0.87). On the Tabriz data the network does not beat the baselines: from weather readings alone it is no better than the training mean in any of four runs, while repeating the previous PM2.5 value reaches an MAE of 2.39 µg/m³. The numbers of the original Kaggle runs are kept further down, labelled as such.

## Problem

Reference analysers for pollutants such as benzene are expensive and are often offline, while cheaper sensor channels and weather readings keep arriving. The task is regression: given one hour of readings from a station (gas sensor responses, other pollutant concentrations, temperature and humidity), estimate the concentration of the target pollutant for that hour.

The data is an hourly time series, which makes evaluation easy to get wrong. If rows are shuffled before splitting, every test hour has neighbours one hour away in the training set, and the score mostly measures interpolation. This project evaluates on the latest part of the period instead and reports simple baselines next to the model.

## Where it is useful

- Filling gaps in a reference measurement from the channels that are still reporting.
- A starting point for sensor calibration work, where a low-cost sensor array is mapped to a reference concentration.
- A small, readable example of how to evaluate a regression model on time-ordered data without leakage.

It is a learning project on public data, not a validated monitoring tool.

## Key features

- Loader for the raw UCI file: `;` separator, decimal commas, empty trailing columns, separator-only lines and the `-200` missing-value marker.
- Chronological train/validation/test split by default; the notebook's shuffled split is one config value away.
- Imputation, feature filtering and Yeo-Johnson or standard scaling fitted on the training split only, for features and target.
- Fixed dense network and a Hyperband search (keras-tuner) that validates on the validation split.
- Test metrics (MAE, RMSE, R2) in the original units of the target, next to a training-mean baseline and a previous-value baseline.
- Prediction command for a new CSV that reuses the saved preprocessor and returns values in original units.
- Tests on synthetic data written in the UCI file format; no dataset or TensorFlow needed to run them.

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[Clean: decimals,<br/>timestamps, -200 to NaN]
    B --> C[Chronological split<br/>train / validation / test]
    C --> D[Fit imputer and scaler<br/>on train only]
    D --> E[Dense network<br/>or Hyperband search]
    C -. validation .-> E
    E --> F[Test metrics<br/>vs baselines]
    E --> G[Predict on a new CSV]
```

| Setting | Value (`configs/default.yaml`) |
|---|---|
| Target | `C6H6(GT)`, hourly benzene concentration from the reference analyser |
| Features | All other numeric columns except `PT08.S2(NMHC)`; columns missing in more than 50% of training rows are dropped |
| Split | Chronological: latest 20% for testing, then the latest 20% of the rest for validation |
| Preprocessing | Median imputation, Yeo-Johnson power transform with standardisation, fitted on the training split; the target gets its own transform |
| Fixed network | Dense 64 + LeakyReLU, dropout 0.2, Dense 128 sigmoid, dropout 0.2, Dense 1 |
| Training | Adam, MSE loss, batch size 32, up to 100 epochs, early stopping on validation loss with patience 10 |
| Tuned network | Dense `units` ReLU, dropout, Dense `units_2` sigmoid, Dense 1 |
| Search space | `units` 32 to 256 step 32, dropout 0.2 to 0.5 step 0.1, `units_2` 32 to 128 step 32, optimizer Adam or SGD |
| Tuner | Hyperband, objective validation loss, `max_epochs` 10, factor 3 |
| Seeds | 42 for Python, NumPy, TensorFlow and the tuner; 6 for the optional shuffled split |

The network and the search space are the ones in the original notebook. Other configs:

- `configs/original_protocol.yaml`: shuffled 80/20 split with `random_state=6` and every column as a feature, to compare with the original run.
- `configs/tapds.yaml`: the second experiment, PM2.5 at three stations (see [Second dataset](#second-dataset-pm25-in-tabriz)).
- `configs/default_longer_search.yaml` and `configs/tapds_longer_training.yaml`: the same data, split, networks and search space with training-side changes only (longer training, larger Hyperband budget). They write to their own output folders; see [Improvement runs](#improvement-runs-training-side-only).

A training run writes `config.yaml`, `split.json`, `preprocessor.joblib`, `model.keras` (the weights with the lowest validation loss) and `val_metrics.json` to its folder. Evaluation reloads the saved split and refuses to run if the data no longer matches it.

## Dataset

**UCI Air Quality.** Hourly averaged responses of a five-sensor gas device together with reference-analyser concentrations, temperature and humidity, recorded at one roadside site in an Italian city (S. De Vito and colleagues, published through the UCI Machine Learning Repository). The notebook used the Kaggle copy `fedesoriano/air-quality-data-set`, file `AirQuality.csv`. In the original run the file had 9,471 rows, of which 9,357 held data, and 15 named columns: `Date`, `Time`, five reference concentrations ending in `(GT)`, five sensor channels starting with `PT08`, and `T`, `RH`, `AH`.

The dataset is not included. Download it, check its licence terms, and place the file here:

```
data/
└── AirQuality.csv
```

To see row counts, split date ranges, the share of missing values per column and each column's rank correlation with the target on the training split:

```bash
python -m air_quality.data --config configs/default.yaml
```

## Results

### Corrected protocol (measured in this repository)

Produced on 2026-12-27 in a private Kaggle notebook on CPU only (4 vCPUs, Python 3.13, TensorFlow 2.21, Keras 3.13, keras-tuner 1.4.8) by [`scripts/kaggle_run.py`](scripts/kaggle_run.py), which runs the documented commands:

```bash
python -m air_quality.data --config configs/default.yaml
python -m air_quality.train --config configs/default.yaml
python -m air_quality.evaluate --run-dir outputs/uci_benzene/baseline --permutation-repeats 10
python -m air_quality.train --config configs/default.yaml --tune
python -m air_quality.evaluate --run-dir outputs/uci_benzene/tuned --permutation-repeats 10
# and the same four commands with configs/tapds.yaml (outputs/tapds_pm25/...)
```

The whole run, including the test suite, took under 7 minutes. Every number below is in the original units of the target (µg/m³) and on the chronological test block, which neither the network nor the tuner saw. The raw files are in [`results/`](results/): `test_metrics.json`, `val_metrics.json`, `history.json`, `best_hyperparameters.json` and the row-level `test_predictions.csv` for each run, and the logs and run details in `results/run_documented/`.

**UCI Air Quality, `C6H6(GT)`.** 8,991 hours with a measured target (366 hours with the `-200` marker dropped). Training 5,754 hours (10 March to 11 November 2004), validation 1,439 hours (to 16 January 2005), test 1,798 hours (16 January to 4 April 2005). Ten inputs: `NMHC(GT)` was dropped by the missing filter (85% missing in the training split) and `PT08.S2(NMHC)` is excluded by the config.

| Model (test block, 1,798 hours) | MAE | RMSE | R2 |
|---|---|---|---|
| Fixed network (`configs/default.yaml`, stopped at epoch 14, best weights from epoch 4) | 2.035 | 2.952 | 0.795 |
| Best of 30 Hyperband trials (160 units, dropout 0.2, 128 units, SGD) | **1.877** | **2.614** | **0.839** |
| Baseline: training mean | 6.066 | 7.083 | -0.181 |
| Baseline: previous measured value | 2.294 | 3.764 | 0.666 |

Both networks beat both baselines on all three metrics. The margin over the previous-value baseline is clear on RMSE (2.61 against 3.76) and smaller on MAE (1.88 against 2.29). The previous-value baseline uses the last measured benzene value, which the network is not given, so the two are not doing the same task; the baseline is there to show how much of the score a trivial rule gets.

The data summary prints a Spearman rank correlation of **1.0000** between `PT08.S2(NMHC)` and `C6H6(GT)` on the 5,754 training hours (log: `results/run_documented/logs/data_summary_default.log`). The channel is a monotone function of the target in this data, which confirms the reason for leaving it out.

**Tabriz, `PM2.5` from weather readings (`PM10` left out).** 43,534 station-hours with a measured target from the three stations. Training 31,343 rows (19 February 2017 to 10 May 2018), validation 3,483 rows (to 29 June 2018), test 8,708 rows (29 June 2018 to 13 January 2019). Five inputs: air temperature, dewpoint, wind direction, wind speed and relative pressure.

| Model (test block, 8,708 rows) | MAE | RMSE | R2 |
|---|---|---|---|
| Reference network from `configs/tapds.yaml` (one unit per layer, SGD, 2 epochs) | 9.593 | 11.787 | -0.388 |
| Better of 2 Hyperband trials (192 units, dropout 0.1, 64 units, Adam, 3 epochs) | 12.363 | 16.240 | -1.635 |
| Baseline: training mean | 9.775 | 11.821 | -0.396 |
| Baseline: previous measured value (same station) | **2.394** | **4.142** | **0.829** |

The network does not beat the baselines here. The reference network is within 0.2 µg/m³ of predicting the training mean, and the tuned network is worse than the mean. The validation block (May and June 2018) is short and comes from one season, while the test block runs from summer into winter; a low validation loss did not carry over to the test block, and this difference in season is a likely reason. Permutation importance of the tuned network is negative for air temperature and dewpoint (shuffling them lowers the test error), which says the relation it learned between temperature and PM2.5 does not hold in the test period.

### Improvement runs (training-side only)

After the documented runs I made three more runs that change training only: same data, split, inputs, networks and search space. They ran on 2026-12-27 in a second Kaggle CPU notebook (27 minutes, including the test suite) with `AQ_RUNSET=improvements` in `scripts/kaggle_run.py`:

```bash
python -m air_quality.train --config configs/default_longer_search.yaml --tune
python -m air_quality.train --config configs/tapds_longer_training.yaml
python -m air_quality.train --config configs/tapds_longer_training.yaml --tune
# each followed by python -m air_quality.evaluate --run-dir <run folder> --permutation-repeats 10
```

| Run | Change from the documented config | Test MAE | Test RMSE | Test R2 |
|---|---|---|---|---|
| UCI, Hyperband, larger budget | `max_epochs` 30 instead of 10 (90 trials instead of 30), early stopping with patience 5; best trial 128 units, dropout 0.2, 64 units, Adam | **1.745** | **2.322** | **0.873** |
| Tabriz, reference network, longer training | Up to 100 epochs with patience 10 instead of 2 epochs (stopped at epoch 17, best weights from epoch 7) | 9.846 | 12.720 | -0.616 |
| Tabriz, Hyperband, larger budget | `max_epochs` 30 and factor 3 instead of 3 and 10 (90 trials instead of 2), patience 5; best trial 128 units, dropout 0.3, 128 units, SGD | 10.667 | 14.776 | -1.181 |

The baselines are the same as above (UCI: 2.294 / 3.764 / 0.666 for the previous value; Tabriz: 2.394 / 4.142 / 0.829 for the previous value and 9.775 / 11.821 / -0.396 for the training mean). The larger search improves the UCI result: of all UCI runs it also has the lowest validation RMSE (2.19), so it would have been chosen without looking at the test block. On Tabriz, longer training and the larger search both lower the validation error (RMSE 9.41 and 7.89, against 11.96 and 9.48 for the documented runs) but raise the test error; none of the four Tabriz runs beats the training mean on the test block. Raw files: `results/uci_benzene_longer_search/` and `results/tapds_pm25_longer_training/`, logs in `results/run_improvements/`.

### Figures

The run shown in the scatter, time-series and importance figures is, for each dataset, the one with the lowest validation RMSE (never chosen on the test block). They are drawn by [`scripts/plot_results.py`](scripts/plot_results.py) from the files in `results/`.

![Horizontal bars of test MAE and RMSE in micrograms per cubic metre for every network run and the two baselines, UCI benzene on the left and Tabriz PM2.5 on the right](assets/test_error_vs_baselines.png)

![Scatter plots of predicted against measured concentration on the test block, with the line y equals x; UCI benzene points lie close to the line, Tabriz PM2.5 points form a cloud with no clear trend](assets/predicted_vs_measured.png)

![Measured and predicted concentration over the first 14 days of each test block: the benzene prediction follows the daily peaks, the PM2.5 prediction at station Bashumal stays in a narrow band and misses the high values at the start of July 2018](assets/test_period_time_series.png)

![Permutation importance on the test block, as the mean increase in mean squared error on the transformed target when one input is shuffled; all UCI inputs are positive with the PT08.S4(NO2) and PT08.S5(O3) sensor channels highest, while for Tabriz air temperature, dewpoint and pressure are negative](assets/permutation_importance.png)

Both plotted runs are the larger-budget Hyperband runs. For benzene the points follow the diagonal but sit above it: most of the remaining error is a systematic offset, not scatter. Over the test block the mean signed error (predicted minus measured) is +1.60 µg/m³ for the larger-budget run, against an MAE of 1.75, and 91% of the test hours are overestimated; the fixed and documented tuned networks show the same pattern (+1.92 and +1.65 µg/m³; `results/test_error_summary.json`, computed from the test predictions by `scripts/plot_results.py`). The model was fitted on March to November 2004 and tested on January to April 2005, so a shift in the relation between sensor responses and benzene over time, such as sensor drift, is a likely cause; I have not tested this. For Tabriz the predictions form a cloud with no clear relation to the measurement, and every run overestimates on average (by 6.2 to 9.5 µg/m³).

### Original Kaggle runs (before the fixes)

All numbers in this subsection were logged by the **original Kaggle runs**. They are not comparable to the measured results above, for the reasons listed after the table, and RMSE was not logged.

UCI Air Quality, target `C6H6(GT)`, shuffled 80/20 split (`random_state=6`), metrics on the Yeo-Johnson-transformed and standardised target:

| Model | Test MSE | Test MAE | Test R2 |
|---|---|---|---|
| Fixed network, 10 epochs | 0.013817 | 0.055449 | 0.987467 |
| Same network trained again later in the notebook, 10 epochs | 0.017879 | 0.056687 | 0.983782 |
| First network after further training (stopped early at epoch 36 of 100) | 0.0017 | not logged | not logged |
| Best Hyperband trial of 30 (192 units, dropout 0.2, 64 units, Adam) | 0.003860 | 0.034198 | 0.996498 |

The best Hyperband trial had a training MSE of 0.004051. The notebook's own comparison ("before" 0.017879, "after" 0.003860) is between a network trained for 10 epochs and the tuned one; the fixed network trained for longer reached a lower test MSE (0.0017) than the tuned network.

Why these numbers are optimistic:

- The split was shuffled, so test hours have training hours right next to them in time.
- Hyperband ranked its trials on the test set, and the same test set was then used to report the best trial.
- The power transform was fitted on all rows, including the test rows and the target.
- `-200` missing-value markers were kept as if they were measurements, in the features and in the target.
- `PT08.S2(NMHC)` was a feature. Its Spearman rank correlation with `C6H6(GT)` is 1.0000 on the training split of the corrected run (see above), so the network could read the target back from it.
- The metrics are in transformed units, so the MAE is not in micrograms per cubic metre.

The corrected protocol gives an R2 of 0.795 to 0.839 in original units on the UCI test block (0.890 to 0.897 on the transformed target), against 0.984 to 0.996 logged by the original run on the transformed target.

`configs/original_protocol.yaml` (shuffled split with every column as a feature) has not been run.

### Second dataset: PM2.5 in Tabriz

The second notebook applies the same approach to the Kaggle dataset `sabermalek/tapds` (folder `TabrizPollution`, one CSV per station: `Abrasan.csv`, `Bashumal.csv`, `RastaKucha.csv`). The three files held 48,962 rows in the original run, with the columns `Time`, `air_temperature`, `dewpoint`, `wind_direction_corr`, `wind_speed`, `relative_pressure`, `PM10` and `PM2.5`. The target is `PM2.5`.

Logged by the original run, shuffled 80/20 split, metrics on the standardised target, `PM10` among the features:

| Model | Test MSE | Test MAE | Test R2 |
|---|---|---|---|
| Reference network (one unit per layer, SGD, 2 epochs) | 0.055106 | 0.062815 | 0.943299 |
| Better of 2 Hyperband trials (160 units, dropout 0.2, 96 units, Adam, 3 epochs) | 0.0000158 | 0.003228 | 0.999984 |

The near-perfect R2 has a simpler cause than I first assumed. The station files write `-9999` for a missing reading, and the notebook kept these as values. `PM10` and `PM2.5` are `-9999` in exactly the same rows (5,428 rows: 4,785 at Abrasan, 44 at Bashumal, 599 at RastaKucha, and no row where only one of the two is missing). With the markers kept, the Pearson correlation between the two columns is 0.996 to 1.000 per station; with the markers removed it is 0.708 to 0.749 (`results/run_documented/data_checks.json`). Predicting `-9999` from `-9999` can explain most of that score. The same split, scaling and tuning issues as above apply.

`configs/tapds.yaml` now treats `-9999` as missing and reads `Time` with the format `%m/%d/%Y %H:%M` (month first, for example `02/19/2017 10:30`), checked on the Kaggle copy of the files. It leaves `PM10` out by default, which turns the task into predicting PM2.5 from weather readings; the measured result of that version is in the table above. A run with `PM10` as an input has not been done.

## Getting started

Requires Python 3.10 or later. The models are small and train on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[train,dev]"    # "train" adds TensorFlow and keras-tuner
```

```bash
# Train the fixed network (settings are in configs/default.yaml)
python -m air_quality.train --config configs/default.yaml

# Or search the hyperparameters with Hyperband
python -m air_quality.train --config configs/default.yaml --tune

# Test metrics and baselines for a run; add --permutation-repeats 10 for feature importance
python -m air_quality.evaluate --run-dir outputs/uci_benzene/baseline

# Predict for a new CSV in the same raw format as the training file
python -m air_quality.predict --run-dir outputs/uci_benzene/baseline --input new_readings.csv --output predictions.csv

# Tests (synthetic data, no TensorFlow or download needed) and lint
pytest
ruff check .
```

What the tests cover: reading and cleaning the raw format, both split protocols, that every preprocessing statistic equals the one computed on the training split, metrics and baselines on arrays with known answers, config validation and command-line parsing. The training, evaluation and prediction entry points are run end to end against a stub that stands in for Keras and records its calls, which checks that the tuner and early stopping receive the validation split and never the test split. Two smoke tests build and fit the real network; they are skipped unless TensorFlow is installed. The full suite, with TensorFlow, passed in the Kaggle notebook that produced the results (74 passed, 1 skipped because it only runs without TensorFlow; log in `results/run_documented/logs/tests.log`).

## Project structure

```
air-quality-prediction/
├── README.md
├── pyproject.toml
├── configs/
│   ├── default.yaml               # UCI benzene, corrected protocol
│   ├── original_protocol.yaml     # UCI benzene, shuffled split and all features
│   ├── tapds.yaml                 # Tabriz PM2.5
│   ├── default_longer_search.yaml # UCI, larger Hyperband budget
│   └── tapds_longer_training.yaml # Tabriz, longer training and larger budget
├── src/air_quality/
│   ├── config.py                  # YAML loading and validation
│   ├── data.py                    # raw CSV reader, cleaning, splits, data summary
│   ├── preprocessing.py           # feature filter, imputer, scaler, target transform
│   ├── model.py                   # Keras network, Hyperband tuner (lazy imports)
│   ├── metrics.py                 # metrics, baselines, permutation importance
│   ├── train.py                   # training and tuning entry point
│   ├── evaluate.py                # test metrics for a saved run
│   ├── predict.py                 # predictions for a new CSV
│   └── utils.py                   # seeding, JSON helpers
├── scripts/
│   ├── kaggle_run.py              # tests and documented commands in a Kaggle CPU notebook
│   └── plot_results.py            # README figures from results/
├── results/                       # metrics, histories, test predictions and logs of the runs
├── assets/                        # README figures
├── tests/
└── notebooks/air_quality_prediction.ipynb   # cleaned copy of the original notebook
```

## Changes from the original notebook

Cell numbers refer to the original notebook `air-quality-prediction` (59 cells, counted from 0).

| Original | Change | Reason |
|---|---|---|
| Cells 5 to 16: only the empty lines were removed; `-200` stayed in the data | `-200` becomes NaN. Rows without a target are dropped, missing feature values are imputed with training medians, and features missing in more than half of the training rows are dropped | A marker value is not a measurement. Left in, it distorts the transform, and rows where features and target carry the marker together are trivially predictable |
| Cells 11, 18, 19: `Date` and `Time` dropped, then duplicate rows dropped | Timestamps are parsed and kept for ordering; only repeated timestamps are dropped | Two different hours with equal readings are not duplicates, and the time order is needed for the split |
| Cells 23 and 27: an outlier filter is defined and described as applied, but never called | The unused function is removed; no rows are filtered, which matches what the notebook actually ran | Dead code and a description that did not match the run |
| Cell 31: one `PowerTransformer` fitted on every row and on the target, before the split | Imputer and transform are fitted on the training split only; the target has its own transform | Statistics from test rows leaked into training |
| Cell 42: shuffled split, 80/20 | Chronological split by default; `split.method: random` restores the shuffled split | Shuffling an hourly series puts neighbours of every test hour in the training set |
| Cells 47 and 57: `tuner.search(..., validation_data=(X_test, y_test))` | The tuner and early stopping see a validation split taken from the training period | Choosing hyperparameters on the test set makes the reported test score optimistic |
| Cell 41: every other column used as a feature | `PT08.S2(NMHC)` is excluded by default (`data.exclude_features`) | It is close to a copy of the target, so including it mostly tests whether the network can read it back |
| Cells 44, 52, 55, 57: MSE, MAE and R2 on the transformed target | Predictions are mapped back to original units before computing MAE, RMSE and R2; the transformed-scale metrics are also saved for comparison | An error on a standardised, power-transformed scale cannot be read as a concentration |
| No baseline | Training-mean baseline, and previous-value baseline for the chronological split | A score needs something simple to be compared with |
| Cell 51: the first network is trained for 100 more epochs after its 10-epoch evaluation | One training run of up to 100 epochs with early stopping; the best weights by validation loss are saved | Same model and stopping rule, one consistent run |
| Cell 57: repeats cells 44 and 47; its second search (`epochs=20`) did not run, the log shows `Reloading Tuner from my_dir/untitled_project/tuner0.json` | Duplicate removed; the tuner is created with `overwrite=True` | The "second" result was the first one loaded from disk |
| Cell 58: a new `PowerTransformer` is fitted on five hand-written rows, and predictions stay in transformed units (the log prints `Predicted = 1.78, Actual = 10.50`) | `predict.py` applies the saved training preprocessor and inverts the target transform | New rows must be transformed with the training statistics, and compared in the same units |
| Cell 46: scikit-learn permutation importance through a custom scorer | A short NumPy implementation with the same definition (increase in MSE, 10 repeats, seed 42), available from `evaluate.py` | Keeps the analysis without wrapping a Keras model as a scikit-learn estimator |
| No seeds apart from `random_state=6` for the split | One seed for Python, NumPy, TensorFlow and the tuner | Repeatable runs |
| Cell 3: `/kaggle/input/...` path; Arabic comments in cells 11, 31, 33, 53, 58; repeated imports | Paths come from the config; comments are in English; imports are in one place | Portability and readability |

For the second notebook (`air-quality-predection2`, 33 cells) the same fixes apply: the `StandardScaler` was fitted on all rows and the target before the split (cell 16), the tuner validated on the test set (cell 25), duplicates were dropped after discarding `Time` (cells 5 and 11), and the 100 "unseen" rows (cell 19) had been scaled together with the training data. `PM10` is excluded by default as described above.

Fixes made when the pipeline was first run on the real files (2026-12-27):

| Before | Change | Reason |
|---|---|---|
| `configs/tapds.yaml` had `missing_marker: null` and `timestamp_format: null` | `missing_marker: -9999` and `timestamp_format: "%m/%d/%Y %H:%M"` | The Tabriz files write `-9999` for missing readings, as the UCI file writes `-200`; the times are month first. Test: `test_tabriz_files_parse_month_first_with_minus_9999_as_missing` |
| `evaluate.py` wrote only summary metrics | It also writes `test_predictions.csv` (timestamp, station, measured, predicted, previous value) | The figures and any error analysis need the row-level predictions. Tested in `test_pipeline.py` |

## Limitations

- **One chronological cut, one seed.** Each result comes from a single training run with seed 42 on a single test block. I have not measured how much the scores move with other seeds or other cut points, so differences of a few hundredths in MAE between runs should not be read as meaningful.
- **Systematic offset on the UCI test block.** The benzene network overestimates on about 84 to 91% of test hours; most of its MAE is this offset. The cause (drift or a seasonal shift) has not been investigated.
- **The Tabriz model does not work.** From the five weather readings the network is no better than the training mean on the test block, in all four runs. Validation on May and June 2018 did not predict test performance from July 2018 to January 2019.
- **Not a forecast.** The model maps the readings of one hour to the target of the same hour. It does not predict future hours, and the previous-value baseline uses information (the last measured target) that the model is not given.
- **Reference columns as inputs.** `CO(GT)`, `NOx(GT)` and `NO2(GT)` come from the same reference station as the target. Where only the sensor array is available, list them in `data.exclude_features`.
- **One site, about one year.** The chronological test block covers only the last part of the period, so it reflects one season and any sensor drift up to then.
- **Simple missing-value handling.** Median imputation ignores the time structure; rows without a target are dropped, so "previous value" can be several hours old.
- **Small search.** The documented Hyperband search runs each trial for at most 10 epochs (3 on Tabriz, 2 trials in total); the larger budget allows 30. In both cases the tuned model is the best trial as trained during the search, not retrained.
- **Second dataset.** The timestamp format and the `-9999` marker are now checked on the Kaggle copy of the files, but a run with `PM10` as an input has not been done, and the few rows that are 30 minutes apart instead of one hour are kept as they are.
- **Saved preprocessor is a pickle.** Load `preprocessor.joblib` files only from runs you produced.

## Next steps

- Repeat the UCI runs with several seeds and report the spread.
- Look into the benzene offset on the test block: compare the error by month, and check whether refitting the scalers or a short recalibration on recent data removes it.
- Run `configs/original_protocol.yaml` to measure how much of the original score came from the shuffled split alone.
- For Tabriz, use a validation block that covers more than one season, and run with `PM10` as an input now that the markers are removed.
- Compare feature sets: sensor channels only, with and without the reference columns.
- Add time-of-day and lagged features, then compare against the previous-value baseline again.
- Evaluate with a rolling origin instead of a single chronological cut.
- Compare with a linear model and gradient boosting on the same split.

## Source

Refactored from my Kaggle notebooks [air quality prediction](https://www.kaggle.com/code/maramkhalid67/air-quality-prediction) and [air _quality _predection2](https://www.kaggle.com/code/maramkhalid67/air-quality-predection2).

The exploratory part of the first notebook (box plots, skewness correction with a Yeo-Johnson transform, density comparisons) follows the approach commonly used in public Kaggle notebooks on this dataset and is not claimed as original. Datasets: UCI Air Quality (S. De Vito and colleagues, UCI Machine Learning Repository; Kaggle copy by fedesoriano) and the Tabriz pollution dataset `tapds` (Kaggle, uploaded by sabermalek). Check each dataset's licence before use.

## Licence

Released under the [MIT License](LICENSE).
