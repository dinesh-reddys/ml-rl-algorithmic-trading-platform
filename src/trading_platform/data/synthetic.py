from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticMarketConfig:
    symbols: tuple[str, ...] = ("AAPL", "MSFT", "NVDA")
    years: int = 5
    seed: int = 7
    start_price: float = 100.0


def generate_synthetic_ohlcv(config: SyntheticMarketConfig | None = None) -> pd.DataFrame:
    """Generate deterministic OHLCV plus sentiment data for demos and tests.

    The simulator intentionally makes sentiment persistent and mildly predictive.
    It is useful for validating the training pipeline without using paid market
    data or storing API keys in the repository.
    """

    config = config or SyntheticMarketConfig()
    rng = np.random.default_rng(config.seed)
    periods = int(252 * config.years)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)
    market_factor = rng.normal(0.00025, 0.009, periods)

    frames: list[pd.DataFrame] = []
    for offset, symbol in enumerate(config.symbols):
        sentiment = _ar1_series(rng, periods, phi=0.82, sigma=0.22)
        idiosyncratic = rng.normal(0.0001 + offset * 0.00004, 0.015 + offset * 0.002, periods)
        returns = market_factor * (0.8 + 0.1 * offset) + idiosyncratic + 0.0025 * sentiment
        close = config.start_price * (1 + offset * 0.35) * np.exp(np.cumsum(returns))

        overnight = rng.normal(0.0, 0.004, periods)
        open_ = np.r_[close[0] * (1 - overnight[0]), close[:-1] * (1 + overnight[1:])]
        spread = np.abs(rng.normal(0.006, 0.003, periods))
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        volume = rng.lognormal(mean=15.0 + offset * 0.08, sigma=0.35, size=periods)
        news_count = rng.poisson(lam=np.clip(4 + np.abs(sentiment) * 7, 1, 20))

        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": symbol,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "news_sentiment": np.clip(sentiment, -1, 1),
                    "news_count": news_count,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def _ar1_series(rng: np.random.Generator, size: int, phi: float, sigma: float) -> np.ndarray:
    values = np.zeros(size)
    for idx in range(1, size):
        values[idx] = phi * values[idx - 1] + rng.normal(0, sigma)
    return np.tanh(values)

