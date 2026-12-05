"""Multi-quantile LightGBM spread-residual estimator with non-crossing rearrangement."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

DEFAULT_QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975)
STALENESS_FEATURE_NAMES: frozenset[str] = frozenset(
    {"log_staleness", "trailing_30d_trade_count", "log_trailing_volume"}
)


class QuantileSpreadModel:
    """Fast CPU LightGBM multi-quantile regressor with guaranteed non-crossing quantiles."""

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        models: dict[float, LGBMRegressor] | None = None,
        feature_names: tuple[str, ...] = (),
        outer_feature_indices: tuple[int, ...] = (),
    ) -> None:
        self.quantiles = tuple(sorted(float(q) for q in quantiles))
        self.models: dict[float, LGBMRegressor] = models or {}
        self.feature_names = feature_names
        self.outer_feature_indices = outer_feature_indices

    @classmethod
    def fit(
        cls,
        features: pd.DataFrame,
        target_residuals: np.ndarray,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        seed: int = 42,
        n_estimators: int = 120,
    ) -> "QuantileSpreadModel":
        """Fit independent quantile boosters; outer bands omit staleness so CQR scales cleanly."""
        q_tuple = tuple(sorted(float(q) for q in quantiles))
        feature_names = tuple(str(c) for c in features.columns)
        outer_indices = tuple(
            i for i, name in enumerate(feature_names) if name not in STALENESS_FEATURE_NAMES
        )
        if not outer_indices:
            outer_indices = tuple(range(len(feature_names)))

        x_full = features.to_numpy(dtype=np.float64)
        x_outer = x_full[:, outer_indices]
        y = np.asarray(target_residuals, dtype=np.float64)
        models: dict[float, LGBMRegressor] = {}

        for idx, q in enumerate(q_tuple):
            reg = LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=n_estimators,
                learning_rate=0.07,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=1e-4,
                reg_lambda=1e-2,
                random_state=seed + idx,
                n_jobs=4,
                verbose=-1,
            )
            x_train = x_full if abs(q - 0.50) <= 1e-9 else x_outer
            reg.fit(x_train, y)
            models[q] = reg

        return cls(
            quantiles=q_tuple,
            models=models,
            feature_names=feature_names,
            outer_feature_indices=outer_indices,
        )

    def predict_quantiles(self, features: pd.DataFrame) -> np.ndarray:
        """Predict non-crossing quantile residuals of shape (N, len(quantiles))."""
        if not self.models:
            raise RuntimeError("QuantileSpreadModel must be fitted before calling predict_quantiles")

        x = features[list(self.feature_names)] if self.feature_names else features
        x_full = x.to_numpy(dtype=np.float64)
        x_outer = x_full[:, self.outer_feature_indices] if self.outer_feature_indices else x_full

        cols = [
            np.asarray(
                self.models[q].booster_.predict(x_full if abs(q - 0.50) <= 1e-9 else x_outer),
                dtype=np.float64,
            )
            for q in self.quantiles
        ]
        raw = np.column_stack(cols)
        # Chernozhukov et al. (2010) row-wise quantile rearrangement eliminates crossings
        return np.sort(raw, axis=1)

    def predict_dict(self, features: pd.DataFrame) -> dict[float, np.ndarray]:
        """Return mapping from quantile level to 1D NumPy predictions."""
        mat = self.predict_quantiles(features)
        return {q: mat[:, idx] for idx, q in enumerate(self.quantiles)}
