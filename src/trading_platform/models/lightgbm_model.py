from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class LightGBMDirectionalModel:
    """LightGBM classifier with a scikit-learn fallback for portable demos."""

    params: dict[str, Any] = field(default_factory=dict)
    model_name: str = "lightgbm-directional"

    def __post_init__(self) -> None:
        try:
            from lightgbm import LGBMClassifier

            default_params = {
                "n_estimators": 220,
                "learning_rate": 0.035,
                "num_leaves": 31,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "objective": "binary",
                "random_state": 42,
            }
            default_params.update(self.params)
            self.model = LGBMClassifier(**default_params)
            self.model_name = "lightgbm-directional"
        except ImportError:
            default_params = {
                "max_iter": 180,
                "learning_rate": 0.04,
                "max_leaf_nodes": 31,
                "l2_regularization": 0.01,
                "random_state": 42,
            }
            default_params.update(self.params)
            self.model = HistGradientBoostingClassifier(**default_params)
            self.model_name = "hist-gradient-boosting-fallback"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMDirectionalModel:
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        scores = self.model.decision_function(X)
        up = 1 / (1 + np.exp(-scores))
        return np.column_stack([1 - up, up])

