from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from trading_platform.features.technical import training_matrix
from trading_platform.models.drift import drift_report
from trading_platform.models.ensemble import ProbabilityEnsemble
from trading_platform.models.lightgbm_model import LightGBMDirectionalModel
from trading_platform.models.splits import WalkForwardSplitter


@dataclass(frozen=True)
class FoldMetrics:
    fold: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float


def evaluate_probabilities(y_true: pd.Series, proba_up: np.ndarray) -> dict[str, float]:
    y_pred = (proba_up >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, proba_up)) if len(set(y_true)) == 2 else 0.5,
    }


def train_walk_forward_ensemble(
    feature_frame: pd.DataFrame,
    splitter: WalkForwardSplitter | None = None,
    include_torch: bool = False,
) -> tuple[ProbabilityEnsemble, list[dict[str, Any]]]:
    X, y, feature_columns = training_matrix(feature_frame)
    splitter = splitter or WalkForwardSplitter()
    fold_reports: list[dict[str, Any]] = []

    for split in splitter.split(len(X)):
        X_train, X_val = X.iloc[split.train_index], X.iloc[split.validation_index]
        y_train, y_val = y.iloc[split.train_index], y.iloc[split.validation_index]

        model = LightGBMDirectionalModel().fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_probabilities(y_val, proba)
        metrics["fold"] = split.fold
        metrics["model"] = model.model_name
        metrics["drift"] = drift_report(X_train.tail(len(X_val)), X_val, feature_columns)
        fold_reports.append(metrics)

    base_model = LightGBMDirectionalModel().fit(X, y)
    calibrated = CalibratedClassifierCV(base_model.model, method="isotonic", cv=3)
    calibrated.fit(X, y)
    base_model.model = calibrated
    models = [base_model]
    weights = [0.72]

    if include_torch:
        try:
            from trading_platform.models.torch_mlp import TorchMLPDirectionalModel

            torch_model = TorchMLPDirectionalModel().fit(X, y)
            models.append(torch_model)
            weights = [0.58, 0.42]
        except RuntimeError:
            pass

    ensemble = ProbabilityEnsemble(
        models=models,
        feature_columns=feature_columns,
        weights=weights,
        model_version="directional-ensemble-v1",
    )
    return ensemble, fold_reports

