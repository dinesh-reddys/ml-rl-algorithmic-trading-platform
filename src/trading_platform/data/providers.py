from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trading_platform.data.synthetic import SyntheticMarketConfig, generate_synthetic_ohlcv


class MarketDataProvider(ABC):
    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Return a normalized market data frame with OHLCV and sentiment columns."""


@dataclass(frozen=True)
class CSVMarketDataProvider(MarketDataProvider):
    path: Path

    def load(self) -> pd.DataFrame:
        frame = pd.read_csv(self.path, parse_dates=["date"])
        return frame.sort_values(["ticker", "date"]).reset_index(drop=True)


@dataclass(frozen=True)
class SyntheticMarketDataProvider(MarketDataProvider):
    config: SyntheticMarketConfig = SyntheticMarketConfig()

    def load(self) -> pd.DataFrame:
        return generate_synthetic_ohlcv(self.config)


@dataclass(frozen=True)
class YFinanceMarketDataProvider(MarketDataProvider):
    symbols: tuple[str, ...]
    period: str = "5y"

    def load(self) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("Install yfinance to use YFinanceMarketDataProvider") from exc

        frames: list[pd.DataFrame] = []
        for symbol in self.symbols:
            data = yf.download(symbol, period=self.period, progress=False, auto_adjust=False)
            if data.empty:
                continue
            data = data.reset_index().rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            data["ticker"] = symbol
            data["news_sentiment"] = 0.0
            data["news_count"] = 0
            frames.append(data[["date", "ticker", "open", "high", "low", "close", "volume", "news_sentiment", "news_count"]])

        if not frames:
            raise ValueError("No market data returned from yfinance")
        return pd.concat(frames, ignore_index=True)

