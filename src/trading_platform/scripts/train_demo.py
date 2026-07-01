from __future__ import annotations

import json
from pathlib import Path

from trading_platform.data.synthetic import SyntheticMarketConfig, generate_synthetic_ohlcv
from trading_platform.features.technical import build_feature_frame, get_feature_columns
from trading_platform.models.splits import WalkForwardSplitter
from trading_platform.models.train import train_walk_forward_ensemble


def main() -> None:
    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)

    raw = generate_synthetic_ohlcv(SyntheticMarketConfig(years=5))
    features = build_feature_frame(raw)
    ensemble, fold_reports = train_walk_forward_ensemble(
        features,
        splitter=WalkForwardSplitter(n_splits=5, min_train_size=504, validation_size=126, step_size=126),
        include_torch=False,
    )

    model_path = output_dir / "directional_ensemble.joblib"
    metrics_path = output_dir / "walk_forward_metrics.json"
    feature_path = output_dir / "feature_columns.json"
    ensemble.save(model_path)
    metrics_path.write_text(json.dumps(fold_reports, indent=2), encoding="utf-8")
    feature_path.write_text(json.dumps(get_feature_columns(features), indent=2), encoding="utf-8")

    print(f"Saved model artifact: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Feature count: {len(get_feature_columns(features))}")


if __name__ == "__main__":
    main()

