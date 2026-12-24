"""The preprocessor learns from the training split only and can be inverted and reloaded."""

import numpy as np
import pytest
from conftest import TARGET
from sklearn.preprocessing import PowerTransformer

from air_quality.data import load_dataset, make_split
from air_quality.preprocessing import Preprocessor, build_arrays


@pytest.fixture
def prepared(config):
    frame, _ = load_dataset(config["data"])
    split = make_split(frame, config["split"])
    return frame, split


def test_feature_selection_uses_config_and_training_missing_share(config, prepared):
    frame, split = prepared
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])

    assert TARGET not in preprocessor.feature_names_
    assert "PT08.S2(NMHC)" not in preprocessor.feature_names_  # excluded in the default config
    assert preprocessor.dropped_features_ == ["NMHC(GT)"]  # about 90% missing in training
    assert len(preprocessor.feature_names_) == 10


def test_statistics_equal_those_of_the_training_split(config, prepared):
    frame, split = prepared
    train = frame.iloc[split.train]
    preprocessor = Preprocessor.from_config(config).fit(train)
    features = preprocessor.feature_names_

    imputer = preprocessor.feature_pipeline_.named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_, train[features].median().to_numpy())
    # The medians of all rows differ, so a fit on the full frame would not pass this test.
    assert not np.allclose(imputer.statistics_, frame[features].median().to_numpy())

    reference = PowerTransformer().fit(train[features].fillna(train[features].median()).to_numpy())
    scaler = preprocessor.feature_pipeline_.named_steps["scale"]
    np.testing.assert_allclose(scaler.lambdas_, reference.lambdas_)

    target_reference = PowerTransformer().fit(train[[TARGET]].to_numpy())
    np.testing.assert_allclose(preprocessor.target_transformer_.lambdas_, target_reference.lambdas_)


def test_standard_scaler_statistics_equal_training_mean_and_std(config, prepared):
    frame, split = prepared
    train = frame.iloc[split.train]
    config["preprocessing"]["scaler"] = "standard"
    preprocessor = Preprocessor.from_config(config).fit(train)
    features = preprocessor.feature_names_

    imputed = train[features].fillna(train[features].median())
    scaler = preprocessor.feature_pipeline_.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, imputed.mean().to_numpy())
    np.testing.assert_allclose(scaler.scale_, imputed.std(ddof=0).to_numpy())
    np.testing.assert_allclose(preprocessor.target_transformer_.mean_, [train[TARGET].mean()])

    arrays = build_arrays(frame, split, preprocessor)
    np.testing.assert_allclose(arrays.features["train"].mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(arrays.targets["train"].std(), 1.0, atol=1e-5)
    # Later rows are scaled with training statistics, so they are not exactly standardised.
    assert not np.allclose(arrays.features["test"].mean(axis=0), 0.0, atol=1e-5)


def test_held_out_rows_do_not_influence_the_fit(config, prepared):
    frame, split = prepared
    fitted = Preprocessor.from_config(config).fit(frame.iloc[split.train])

    disturbed = frame.copy()
    held_out = np.concatenate([split.val, split.test])
    numeric = [*fitted.feature_names_, TARGET]
    disturbed.loc[held_out, numeric] = disturbed.loc[held_out, numeric] * 50 + 1000
    refitted = Preprocessor.from_config(config).fit(disturbed.iloc[split.train])

    np.testing.assert_array_equal(
        fitted.transform_features(frame.iloc[split.train]),
        refitted.transform_features(disturbed.iloc[split.train]),
    )
    np.testing.assert_array_equal(
        fitted.target_transformer_.lambdas_, refitted.target_transformer_.lambdas_
    )


def test_missing_values_are_imputed_with_training_medians(config, prepared):
    frame, split = prepared
    config["preprocessing"]["scaler"] = "standard"
    train = frame.iloc[split.train]
    preprocessor = Preprocessor.from_config(config).fit(train)

    row = frame.iloc[split.test[:1]].copy()
    row["CO(GT)"] = np.nan
    transformed = preprocessor.transform_features(row)
    assert np.isfinite(transformed).all()
    # A value equal to the training median sits at (median - mean) / std after scaling.
    position = preprocessor.feature_names_.index("CO(GT)")
    column = train["CO(GT)"]
    filled = column.fillna(column.median())
    expected = (column.median() - filled.mean()) / filled.std(ddof=0)
    assert transformed[0, position] == pytest.approx(expected, abs=1e-5)


def test_column_without_training_values_is_dropped_at_any_threshold(config, prepared):
    frame, split = prepared
    config["preprocessing"]["max_missing_fraction"] = 1.0
    frame = frame.copy()
    frame.loc[split.train, "NMHC(GT)"] = np.nan
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])

    assert preprocessor.dropped_features_ == ["NMHC(GT)"]
    assert build_arrays(frame, split, preprocessor).features["test"].shape[1] == 10


def test_target_transform_round_trips(config, prepared):
    frame, split = prepared
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    raw = frame[TARGET].to_numpy()

    scaled = preprocessor.transform_target(raw)
    assert abs(scaled[split.train].mean()) < 1e-5
    np.testing.assert_allclose(preprocessor.inverse_transform_target(scaled), raw, rtol=1e-4)


def test_inverse_outside_the_invertible_range_falls_back_to_training_extremes(config, prepared):
    frame, split = prepared
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    restored = preprocessor.inverse_transform_target(np.array([-1e6, 0.0, 1e6]))

    assert np.isfinite(restored).all()
    assert restored[0] <= restored[1] <= restored[2]


def test_target_can_be_left_untransformed(config, prepared):
    frame, split = prepared
    config["preprocessing"]["transform_target"] = False
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    arrays = build_arrays(frame, split, preprocessor)

    np.testing.assert_allclose(arrays.targets["val"], arrays.raw_targets["val"], rtol=1e-6)
    np.testing.assert_allclose(preprocessor.inverse_transform_target([1.5, 2.5]), [1.5, 2.5])


def test_build_arrays_matches_the_split(config, prepared):
    frame, split = prepared
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    arrays = build_arrays(frame, split, preprocessor)

    for name, indices in split.as_dict().items():
        assert arrays.features[name].shape == (len(indices), len(preprocessor.feature_names_))
        assert arrays.features[name].dtype == np.float32
        assert np.isfinite(arrays.features[name]).all()
        np.testing.assert_array_equal(arrays.raw_targets[name], frame[TARGET].to_numpy()[indices])


def test_save_and_load_give_identical_transforms(tmp_path, config, prepared):
    frame, split = prepared
    preprocessor = Preprocessor.from_config(config).fit(frame.iloc[split.train])
    path = tmp_path / "preprocessor.joblib"
    preprocessor.save(path)
    loaded = Preprocessor.load(path)

    rows = frame.iloc[split.test]
    np.testing.assert_array_equal(
        loaded.transform_features(rows), preprocessor.transform_features(rows)
    )
    assert loaded.feature_names_ == preprocessor.feature_names_
    with pytest.raises(FileNotFoundError, match="fitted preprocessor"):
        Preprocessor.load(tmp_path / "absent.joblib")


def test_clear_errors_for_missing_columns_and_empty_feature_set(config, prepared):
    frame, split = prepared
    train = frame.iloc[split.train]
    preprocessor = Preprocessor.from_config(config).fit(train)
    with pytest.raises(KeyError, match="missing feature columns"):
        preprocessor.transform_features(frame.drop(columns=["T"]))

    every_feature = [column for column in frame.columns if column != TARGET]
    with pytest.raises(ValueError, match="No feature columns"):
        Preprocessor(TARGET, exclude_features=every_feature).fit(train)
    with pytest.raises(ValueError, match="Unknown scaler"):
        Preprocessor(TARGET, scaler="minmax").fit(train)
