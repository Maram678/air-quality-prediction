# Air Quality Prediction with a Dense Neural Network

A dense neural network (Keras) that estimates an air pollutant concentration from the other readings of a monitoring station: benzene, `C6H6(GT)`, on the UCI Air Quality dataset, and PM2.5 on a second dataset from Tabriz. The repository turns two of my Kaggle notebooks into a package with data cleaning, a leak-free preprocessing pipeline, training, Hyperband tuning, evaluation against naive baselines and a prediction command.

**Status:** the numbers in [Results](#results) come from the original Kaggle runs, which used a shuffled split and the test set for tuning. The corrected pipeline in this repository has not been trained yet, so it has no results of its own.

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

All numbers below were logged by the **original Kaggle runs**. They are not comparable to what this repository will produce, for the reasons listed after the table, and RMSE was not logged.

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
- `PT08.S2(NMHC)` was a feature. This channel is known to follow `C6H6(GT)` very closely in this dataset; I have not measured it in this repository, and the data summary command above prints the correlation.
- The metrics are in transformed units, so the MAE is not in micrograms per cubic metre.

The corrected protocol (chronological split, training-only preprocessing, validation-only tuning, default feature list) **has not been run**. Scores are expected to be lower than the ones above. To produce them:

```bash
python -m air_quality.train --config configs/default.yaml
python -m air_quality.train --config configs/default.yaml --tune
python -m air_quality.evaluate --run-dir outputs/uci_benzene/baseline
python -m air_quality.evaluate --run-dir outputs/uci_benzene/tuned
```

### Second dataset: PM2.5 in Tabriz

The second notebook applies the same approach to the Kaggle dataset `sabermalek/tapds` (folder `TabrizPollution`, one CSV per station: `Abrasan.csv`, `Bashumal.csv`, `RastaKucha.csv`). The three files held 48,962 rows in the original run, with the columns `Time`, `air_temperature`, `dewpoint`, `wind_direction_corr`, `wind_speed`, `relative_pressure`, `PM10` and `PM2.5`. The target is `PM2.5`.

Logged by the original run, shuffled 80/20 split, metrics on the standardised target, `PM10` among the features:

| Model | Test MSE | Test MAE | Test R2 |
|---|---|---|---|
| Reference network (one unit per layer, SGD, 2 epochs) | 0.055106 | 0.062815 | 0.943299 |
| Better of 2 Hyperband trials (160 units, dropout 0.2, 96 units, Adam, 3 epochs) | 0.0000158 | 0.003228 | 0.999984 |

An R2 of 0.99998 after three epochs suggests that PM2.5 is very nearly a function of PM10 in this data, so the model had little to learn from the weather columns. The same split, scaling and tuning issues as above apply. `configs/tapds.yaml` therefore leaves `PM10` out by default, which turns the task into predicting PM2.5 from weather readings; this version has not been run either. The format of the `Time` column is not confirmed, because the notebook dropped the column without parsing it, so `data.timestamp_format` may need to be set before the first run.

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

What the tests cover: reading and cleaning the raw format, both split protocols, that every preprocessing statistic equals the one computed on the training split, metrics and baselines on arrays with known answers, config validation and command-line parsing. The training, evaluation and prediction entry points are run end to end against a stub that stands in for Keras and records its calls, which checks that the tuner and early stopping receive the validation split and never the test split. Two smoke tests build and fit the real network; they are skipped unless TensorFlow is installed. Building, tuning and training the real network have not been executed for this repository.

## Project structure

```
air-quality-prediction/
├── README.md
├── pyproject.toml
├── configs/
│   ├── default.yaml               # UCI benzene, corrected protocol
│   ├── original_protocol.yaml     # UCI benzene, shuffled split and all features
│   └── tapds.yaml                 # Tabriz PM2.5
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

## Limitations

- **No results for the corrected pipeline.** Everything in the Results section predates the fixes.
- **Not a forecast.** The model maps the readings of one hour to the target of the same hour. It does not predict future hours, and the previous-value baseline uses information (the last measured target) that the model is not given.
- **Reference columns as inputs.** `CO(GT)`, `NOx(GT)` and `NO2(GT)` come from the same reference station as the target. Where only the sensor array is available, list them in `data.exclude_features`.
- **One site, about one year.** The chronological test block covers only the last part of the period, so it reflects one season and any sensor drift up to then.
- **Simple missing-value handling.** Median imputation ignores the time structure; rows without a target are dropped, so "previous value" can be several hours old.
- **Small search.** Hyperband runs each trial for at most 10 epochs, and the tuned model is the best trial as trained during the search, not retrained.
- **Second dataset is less checked.** Its timestamp format and the effect of removing `PM10` are unverified.
- **Saved preprocessor is a pickle.** Load `preprocessor.joblib` files only from runs you produced.

## Next steps

- Run the corrected protocol on both datasets and record the results next to the baselines.
- Compare feature sets: sensor channels only, with and without the reference columns.
- Add time-of-day and lagged features, then compare against the previous-value baseline again.
- Evaluate with a rolling origin instead of a single chronological cut.
- Compare with a linear model and gradient boosting on the same split.

## Source

Refactored from my Kaggle notebooks [air quality prediction](https://www.kaggle.com/code/maramkhalid67/air-quality-prediction) and [air _quality _predection2](https://www.kaggle.com/code/maramkhalid67/air-quality-predection2).

The exploratory part of the first notebook (box plots, skewness correction with a Yeo-Johnson transform, density comparisons) follows the approach commonly used in public Kaggle notebooks on this dataset and is not claimed as original. Datasets: UCI Air Quality (S. De Vito and colleagues, UCI Machine Learning Repository; Kaggle copy by fedesoriano) and the Tabriz pollution dataset `tapds` (Kaggle, uploaded by sabermalek). Check each dataset's licence before use.

## Licence

Released under the [MIT License](LICENSE).
