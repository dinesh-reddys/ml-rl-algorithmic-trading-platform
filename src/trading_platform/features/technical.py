from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "volume",
}


def build_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free technical, risk, and sentiment features.

    All feature columns use only current or historical rows for each ticker.
    Future information is isolated in target columns prefixed with ``target_``
    or ``future_`` and should be dropped before model inference.
    """

    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required market data columns: {sorted(missing)}")

    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if "news_sentiment" not in frame:
        frame["news_sentiment"] = 0.0
    if "news_count" not in frame:
        frame["news_count"] = 0

    pieces = []
    for _, group in frame.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        pieces.append(_build_symbol_features(group.reset_index(drop=True)))

    features = pd.concat(pieces, ignore_index=True)
    feature_columns = get_feature_columns(features)
    features[feature_columns] = features[feature_columns].replace([np.inf, -np.inf], np.nan)
    return features


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "date",
        "timestamp",
        "ticker",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "future_return_1d",
        "target_next_session_up",
    }
    return [column for column in frame.columns if column not in excluded]


def training_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    feature_columns = get_feature_columns(frame)
    usable = frame.dropna(subset=feature_columns + ["target_next_session_up"]).copy()
    X = usable[feature_columns]
    y = usable["target_next_session_up"].astype(int)
    return X, y, feature_columns


def _build_symbol_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_ = out["open"].astype(float)
    volume = out["volume"].astype(float)
    sentiment = out["news_sentiment"].astype(float)
    news_count = out["news_count"].astype(float)

    out["return_1d"] = close.pct_change()
    out["log_return_1d"] = np.log(close).diff()
    out["gap_open"] = open_ / close.shift(1) - 1
    out["range_pct"] = (high - low) / close
    out["close_position"] = (close - low) / (high - low).replace(0, np.nan)

    for window in (2, 3, 5, 10, 20, 60):
        out[f"return_{window}d"] = close.pct_change(window)
        out[f"momentum_{window}d"] = close / close.shift(window) - 1

    for window in (5, 10, 20, 50, 100, 200):
        sma = close.rolling(window, min_periods=window).mean()
        out[f"sma_{window}_ratio"] = close / sma - 1

    for span in (5, 10, 20, 50):
        ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
        out[f"ema_{span}_ratio"] = close / ema - 1

    for window in (5, 10, 20, 60):
        out[f"realized_vol_{window}d"] = out["log_return_1d"].rolling(window, min_periods=window).std()
        out[f"downside_vol_{window}d"] = (
            out["log_return_1d"].where(out["log_return_1d"] < 0, 0.0)
            .rolling(window, min_periods=window)
            .std()
        )

    for window in (5, 20, 60):
        volume_mean = volume.rolling(window, min_periods=window).mean()
        volume_std = volume.rolling(window, min_periods=window).std()
        out[f"volume_z_{window}d"] = (volume - volume_mean) / volume_std.replace(0, np.nan)

    out["volume_change_1d"] = volume.pct_change()
    out["volume_change_5d"] = volume.pct_change(5)
    out["dollar_volume_log"] = np.log1p(close * volume)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    out["true_range_pct"] = true_range / close
    out["atr_14"] = true_range.rolling(14, min_periods=14).mean() / close

    out["rsi_5"] = _rsi(close, 5)
    out["rsi_14"] = _rsi(close, 14)
    macd = close.ewm(span=12, adjust=False, min_periods=12).mean() - close.ewm(
        span=26,
        adjust=False,
        min_periods=26,
    ).mean()
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_line"] = macd / close
    out["macd_signal"] = macd_signal / close
    out["macd_hist"] = (macd - macd_signal) / close

    rolling_mean_20 = close.rolling(20, min_periods=20).mean()
    rolling_std_20 = close.rolling(20, min_periods=20).std()
    out["bollinger_z_20"] = (close - rolling_mean_20) / rolling_std_20.replace(0, np.nan)
    out["bollinger_width_20"] = (4 * rolling_std_20) / rolling_mean_20

    for window in (20, 60):
        rolling_high = close.rolling(window, min_periods=window).max()
        rolling_low = close.rolling(window, min_periods=window).min()
        out[f"price_percentile_{window}d"] = (close - rolling_low) / (rolling_high - rolling_low).replace(0, np.nan)
        out[f"drawdown_{window}d"] = close / rolling_high - 1

    for window in (3, 5, 10, 20):
        out[f"sentiment_ma_{window}d"] = sentiment.rolling(window, min_periods=window).mean()
    out["sentiment"] = sentiment
    out["sentiment_delta_1d"] = sentiment.diff()
    out["sentiment_vol_10d"] = sentiment.rolling(10, min_periods=10).std()
    out["news_count_z_20d"] = (
        (news_count - news_count.rolling(20, min_periods=20).mean())
        / news_count.rolling(20, min_periods=20).std().replace(0, np.nan)
    )
    out["news_intensity_log"] = np.log1p(news_count)
    out["sentiment_x_news"] = sentiment * np.log1p(news_count)

    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter

    out["future_return_1d"] = close.shift(-1) / close - 1
    target = (out["future_return_1d"] > 0).astype(float)
    target[out["future_return_1d"].isna()] = np.nan
    out["target_next_session_up"] = target
    return out


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + relative_strength))
