import pandas as pd

from trading_platform.data.synthetic import SyntheticMarketConfig, generate_synthetic_ohlcv
from trading_platform.features.technical import (
    build_feature_frame,
    get_feature_columns,
    training_matrix,
)


def test_feature_builder_creates_45_plus_leakage_free_features() -> None:
    raw = generate_synthetic_ohlcv(SyntheticMarketConfig(symbols=("AAPL",), years=2, seed=11))
    features = build_feature_frame(raw)
    feature_columns = get_feature_columns(features)

    assert len(feature_columns) >= 45
    assert "future_return_1d" not in feature_columns
    assert "target_next_session_up" not in feature_columns
    assert "timestamp" not in feature_columns


def test_target_uses_next_session_close_only() -> None:
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=4, freq="B"),
            "ticker": "AAPL",
            "open": [10.0, 11.0, 10.5, 12.0],
            "high": [11.0, 11.5, 12.0, 12.5],
            "low": [9.5, 10.0, 10.0, 11.5],
            "close": [10.0, 11.0, 10.0, 12.0],
            "volume": [1000, 1100, 1200, 1300],
            "news_sentiment": [0.0, 0.1, -0.2, 0.2],
            "news_count": [1, 2, 1, 3],
        }
    )

    features = build_feature_frame(raw)

    assert features.loc[0, "target_next_session_up"] == 1.0
    assert features.loc[1, "target_next_session_up"] == 0.0
    assert features.loc[2, "target_next_session_up"] == 1.0
    assert pd.isna(features.loc[3, "target_next_session_up"])


def test_training_matrix_drops_warmup_and_target_na_rows() -> None:
    raw = generate_synthetic_ohlcv(SyntheticMarketConfig(symbols=("MSFT",), years=2, seed=22))
    features = build_feature_frame(raw)
    X, y, feature_columns = training_matrix(features)

    assert len(X) == len(y)
    assert not X.isna().any().any()
    assert set(y.unique()).issubset({0, 1})
    assert list(X.columns) == feature_columns

