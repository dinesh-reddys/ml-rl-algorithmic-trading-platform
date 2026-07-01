from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd


class ProbabilityModel(Protocol):
    model_name: str

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        ...


@dataclass
class ProbabilityEnsemble:
    models: list[ProbabilityModel]
    feature_columns: list[str]
    weights: list[float] | None = None
    model_version: str = "ensemble-v1"

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("At least one model is required")
        if self.weights is None:
            self.weights = [1.0 / len(self.models)] * len(self.models)
        total = float(sum(self.weights))
        if total <= 0:
            raise ValueError("Model weights must sum to a positive value")
        self.weights = [weight / total for weight in self.weights]

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probabilities = []
        for model, weight in zip(self.models, self.weights, strict=True):
            probabilities.append(model.predict_proba(X)[:, 1] * weight)
        up = np.sum(probabilities, axis=0)
        return np.column_stack([1 - up, up])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> ProbabilityEnsemble:
        return joblib.load(path)


@dataclass
class HeuristicProbabilityModel:
    """Fallback model used when no trained artifact is present."""

    feature_columns: list[str]
    model_name: str = "heuristic-momentum-sentiment"

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, np.ndarray):
            values = pd.DataFrame(X, columns=self.feature_columns[: X.shape[1]])
        else:
            values = X.copy()

        def get(column: str, default: float = 0.0) -> pd.Series:
            if column in values:
                return values[column].fillna(default)
            return pd.Series(default, index=values.index)

        score = (
            3.0 * get("momentum_5d")
            + 2.2 * get("momentum_20d")
            + 0.35 * get("sentiment")
            + 0.15 * get("sentiment_ma_5d")
            - 6.0 * get("realized_vol_20d")
            - 1.5 * get("drawdown_20d").abs()
        )
        up = 1 / (1 + np.exp(-score.clip(-8, 8)))
        return np.column_stack([1 - up.to_numpy(), up.to_numpy()])

