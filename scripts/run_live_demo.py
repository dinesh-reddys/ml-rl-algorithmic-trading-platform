from __future__ import annotations

import asyncio

from trading_platform.data.synthetic import SyntheticMarketConfig, generate_synthetic_ohlcv
from trading_platform.schemas import QuoteEvent
from trading_platform.services.signal_engine import SignalEngine


async def main() -> None:
    raw = generate_synthetic_ohlcv(SyntheticMarketConfig(years=1))
    engine = SignalEngine()
    for row in raw.tail(12).to_dict(orient="records"):
        quote = QuoteEvent(
            ticker=row["ticker"],
            timestamp=row["date"],
            open=row["open"],
            high=row["high"],
            low=row["low"],
            close=row["close"],
            volume=row["volume"],
            news_sentiment=row["news_sentiment"],
            news_count=row["news_count"],
        )
        signal = await engine.predict(quote)
        print(
            f"{signal.timestamp:%Y-%m-%d} {signal.ticker:<5} "
            f"{signal.action:<4} p_up={signal.probability_up:.3f} "
            f"conf={signal.confidence:.3f} latency={signal.latency_ms:.2f}ms"
        )


if __name__ == "__main__":
    asyncio.run(main())

