"""Feature and target transforms, fitted on the training split only."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from air_quality.data import SPLIT_NAMES, candidate_features


def _make_scaler(name):
    if name == "power":
        # Yeo-Johnson reduces the skew of the sensor readings; standardize=True also centres them.
        return PowerTransformer(method="yeo-johnson", standardize=True)
    if name == "standard":
        return StandardScaler()
    raise ValueError(f"Unknown scaler {name!r}; use 'power' or 'standard'.")


class Preprocessor:
    """Select features, impute missing values and scale features and target.

    Everything that is learned from data (which features are too sparse, imputation medians,
    transform parameters) comes from the frame passed to ``fit``, which must be the training split.
    """

    def __init__(
        self,
        target,
        exclude_features=(),
        scaler="power",
        transform_target=True,
        max_missing_fraction=0.5,
    ):
        self.target = target
        self.exclude_features = list(exclude_features)
        self.scaler = scaler
        self.transform_target_enabled = transform_target
        self.max_missing_fraction = max_missing_fraction

    @classmethod
    def from_config(cls, config):
        """Build an unfitted preprocessor from the full config."""
        return cls(
            target=config["data"]["target"],
            exclude_features=config["data"]["exclude_features"],
            scaler=config["preprocessing"]["scaler"],
            transform_target=config["preprocessing"]["transform_target"],
            max_missing_fraction=config["preprocessing"]["max_missing_fraction"],
        )

    def fit(self, train_frame):
        """Learn the feature list, imputation values and transforms from the training rows."""
        candidates = candidate_features(train_frame, self.target, self.exclude_features)
        missing_share = train_frame[candidates].isna().mean()
        # A column with no training values at all cannot be imputed, whatever the threshold says.
        too_sparse = (missing_share > self.max_missing_fraction) | (missing_share >= 1.0)
        self.dropped_features_ = [column for column in candidates if too_sparse[column]]
        self.feature_names_ = [column for column in candidates if not too_sparse[column]]
        if not self.feature_names_:
            raise ValueError("No feature columns are left after exclusions and the missing filter.")

        self.feature_pipeline_ = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", _make_scaler(self.scaler))]
        )
        self.feature_pipeline_.fit(train_frame[self.feature_names_].to_numpy(dtype=float))

        target_values = train_frame[self.target].to_numpy(dtype=float)
        self.target_min_ = float(target_values.min())
        self.target_max_ = float(target_values.max())
        self.target_transformer_ = None
        if self.transform_target_enabled:
            self.target_transformer_ = _make_scaler(self.scaler).fit(target_values.reshape(-1, 1))
        return self

    def transform_features(self, frame):
        """Return the model inputs for a frame as a float32 array."""
        absent = [column for column in self.feature_names_ if column not in frame.columns]
        if absent:
            raise KeyError(f"Input is missing feature columns the model was trained on: {absent}")
        values = frame[self.feature_names_].to_numpy(dtype=float)
        return self.feature_pipeline_.transform(values).astype(np.float32)

    def transform_target(self, values):
        """Map target values in original units to the scale the network is trained on."""
        values = np.asarray(values, dtype=float).reshape(-1, 1)
        if self.target_transformer_ is None:
            return values.ravel().astype(np.float32)
        return self.target_transformer_.transform(values).ravel().astype(np.float32)

    def inverse_transform_target(self, values):
        """Map network outputs back to the original units of the target."""
        values = np.asarray(values, dtype=float).reshape(-1, 1)
        if self.target_transformer_ is None:
            return values.ravel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            restored = self.target_transformer_.inverse_transform(values).ravel()
        # The inverse Yeo-Johnson transform is undefined beyond a bound that depends on lambda.
        # An output past that bound is replaced by the nearest extreme seen in training.
        undefined = ~np.isfinite(restored)
        if undefined.any():
            restored[undefined] = np.where(
                values.ravel()[undefined] > 0, self.target_max_, self.target_min_
            )
        return restored

    def save(self, path):
        """Persist the fitted preprocessor next to the model."""
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        """Load a preprocessor saved by ``save``."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing fitted preprocessor: {path}. Run `python -m air_quality.train` first."
            )
        return joblib.load(path)


@dataclass
class Arrays:
    """Model-ready arrays per split: scaled features, scaled target and target in original units."""

    features: dict
    targets: dict
    raw_targets: dict


def build_arrays(frame, split, preprocessor):
    """Apply a fitted preprocessor to each split of a cleaned frame."""
    arrays = Arrays(features={}, targets={}, raw_targets={})
    for name, indices in zip(SPLIT_NAMES, (split.train, split.val, split.test)):
        rows = frame.iloc[indices]
        raw = rows[preprocessor.target].to_numpy(dtype=float)
        arrays.features[name] = preprocessor.transform_features(rows)
        arrays.targets[name] = preprocessor.transform_target(raw)
        arrays.raw_targets[name] = raw
    return arrays
