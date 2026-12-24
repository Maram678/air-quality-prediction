"""Metric functions, baselines and permutation importance on arrays with known answers."""

import numpy as np
import pandas as pd
import pytest

from air_quality.data import STATION
from air_quality.metrics import (
    mean_baseline,
    permutation_importance,
    persistence_baseline,
    regression_metrics,
)


def test_regression_metrics_on_known_arrays():
    metrics = regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 8.0])
    # Errors are 0, 0, 0, 4: MAE 1, MSE 4, RMSE 2; total sum of squares is 5, so R2 = 1 - 16/5.
    assert metrics == pytest.approx({"mae": 1.0, "mse": 4.0, "rmse": 2.0, "r2": -2.2})


def test_perfect_and_mean_predictions():
    y = np.array([2.0, 4.0, 6.0, 8.0])
    assert regression_metrics(y, y) == pytest.approx({"mae": 0, "mse": 0, "rmse": 0, "r2": 1})
    # Predicting the mean of the same values gives R2 = 0 by definition.
    assert regression_metrics(y, np.full(4, y.mean()))["r2"] == pytest.approx(0.0)


def test_metrics_accept_column_vectors_and_reject_bad_input():
    column = np.array([[1.0], [2.0], [3.0]])
    assert regression_metrics(column, [1.0, 2.0, 5.0])["mae"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="Shape mismatch"):
        regression_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="empty"):
        regression_metrics([], [])
    assert np.isnan(regression_metrics([3.0, 3.0], [3.0, 4.0])["r2"])


def test_mean_baseline_uses_the_training_mean():
    predictions = mean_baseline([1.0, 2.0, 6.0], n_rows=4)
    np.testing.assert_array_equal(predictions, [3.0, 3.0, 3.0, 3.0])
    # Test targets with a different mean: the baseline scores below zero, as it should.
    assert regression_metrics([10.0, 12.0, 14.0, 16.0], predictions)["r2"] < 0


def test_persistence_baseline_predicts_the_previous_value():
    frame = pd.DataFrame({STATION: "a", "y": [5.0, 7.0, 6.0, 9.0]})
    np.testing.assert_array_equal(
        persistence_baseline(frame, "y", fallback=-1.0), [-1.0, 5.0, 7.0, 6.0]
    )


def test_persistence_baseline_does_not_mix_stations():
    frame = pd.DataFrame({STATION: ["a", "b", "a", "b", "a"], "y": [1.0, 100.0, 2.0, 200.0, 3.0]})
    np.testing.assert_array_equal(
        persistence_baseline(frame, "y", fallback=0.0), [0.0, 0.0, 1.0, 100.0, 2.0]
    )


def test_permutation_importance_ranks_features_by_their_weight():
    rng = np.random.default_rng(0)
    features = rng.standard_normal((400, 3))
    weights = np.array([3.0, 0.0, 1.0])
    targets = features @ weights

    importances = permutation_importance(lambda x: x @ weights, features, targets, n_repeats=5)

    # Shuffling a column with weight w and unit variance adds about 2 * w^2 to the MSE.
    assert importances[1] == pytest.approx(0.0, abs=1e-12)
    assert importances[0] == pytest.approx(18.0, rel=0.25)
    assert importances[2] == pytest.approx(2.0, rel=0.25)
    again = permutation_importance(lambda x: x @ weights, features, targets, n_repeats=5)
    np.testing.assert_array_equal(importances, again)
