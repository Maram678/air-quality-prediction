"""Smoke tests against real TensorFlow and keras-tuner; skipped when they are not installed."""

import numpy as np
import pytest
from conftest import REPO_ROOT

from air_quality.config import load_config
from air_quality.model import build_model, build_tunable_model, predict_array

pytest.importorskip("tensorflow")


@pytest.fixture
def default_config():
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def test_fixed_network_trains_for_one_epoch(default_config):
    rng = np.random.default_rng(0)
    features = rng.standard_normal((64, 5)).astype(np.float32)
    targets = features.sum(axis=1)

    model = build_model(5, default_config["model"])
    assert model.output_shape == (None, 1)
    history = model.fit(
        features[:48],
        targets[:48],
        validation_data=(features[48:], targets[48:]),
        epochs=1,
        batch_size=16,
        verbose=0,
    )
    assert "val_loss" in history.history
    assert predict_array(model, features).shape == (64,)


def test_tunable_network_builds_from_the_search_space(default_config):
    keras_tuner = pytest.importorskip("keras_tuner")
    model = build_tunable_model(keras_tuner.HyperParameters(), 5, default_config["tuner"])
    assert model.output_shape == (None, 1)
