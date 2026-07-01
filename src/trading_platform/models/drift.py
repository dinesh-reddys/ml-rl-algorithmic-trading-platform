from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute PSI for one feature. Values above ~0.2 deserve review."""

    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        return 0.0

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.maximum(ref_counts / max(1, ref_counts.sum()), epsilon)
    cur_pct = np.maximum(cur_counts / max(1, cur_counts.sum()), epsilon)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_columns: list[str],
    threshold: float = 0.2,
) -> dict[str, float | list[str]]:
    scores = {
        column: population_stability_index(reference[column], current[column])
        for column in feature_columns
        if column in reference and column in current
    }
    drifted = [column for column, score in scores.items() if score >= threshold]
    return {
        "max_psi": max(scores.values(), default=0.0),
        "mean_psi": float(np.mean(list(scores.values()))) if scores else 0.0,
        "drifted_features": drifted,
    }

