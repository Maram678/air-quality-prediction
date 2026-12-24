"""Regression metrics, naive baselines and permutation importance (NumPy and pandas only)."""

import numpy as np

from air_quality.data import STATION


def regression_metrics(y_true, y_pred):
    """Return MAE, MSE, RMSE and R2 for two equally long arrays."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} targets, {y_pred.shape} predictions.")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    errors = y_true - y_pred
    mse = float(np.mean(errors**2))
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    # R2 is undefined when the targets are constant.
    r2 = float("nan") if total == 0.0 else 1.0 - float(np.sum(errors**2)) / total
    return {"mae": float(np.mean(np.abs(errors))), "mse": mse, "rmse": mse**0.5, "r2": r2}


def mean_baseline(train_targets, n_rows):
    """Predict the training mean for every row."""
    return np.full(n_rows, float(np.mean(train_targets)))


def persistence_baseline(frame, target, fallback):
    """Predict each row's target as the previous observed value at the same station.

    The frame must be the full cleaned frame in time order, so the first test row can look back
    into the validation block. ``fallback`` fills rows that have no earlier value.
    """
    previous = frame.groupby(STATION, sort=False)[target].shift(1)
    return previous.fillna(fallback).to_numpy(dtype=float)


def permutation_importance(predict, features, targets, n_repeats=10, seed=42):
    """Mean increase in MSE when one feature column is shuffled, for each column.

    ``predict`` maps a feature array to predictions on the same scale as ``targets``.
    """
    rng = np.random.default_rng(seed)
    features = np.asarray(features)
    base_mse = regression_metrics(targets, predict(features))["mse"]
    importances = np.zeros(features.shape[1])
    for column in range(features.shape[1]):
        increases = []
        for _ in range(n_repeats):
            shuffled = features.copy()
            shuffled[:, column] = rng.permutation(shuffled[:, column])
            increases.append(regression_metrics(targets, predict(shuffled))["mse"] - base_mse)
        importances[column] = np.mean(increases)
    return importances
