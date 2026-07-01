import asyncio
from datetime import UTC, datetime

from trading_platform.schemas import QuoteEvent, SignalAction
from trading_platform.services.signal_engine import SignalEngine, SignalThresholds


def test_signal_engine_generates_response_and_logs_latest() -> None:
    async def run() -> None:
        engine = SignalEngine(thresholds=SignalThresholds(buy=0.51, sell=0.49))
        quote = QuoteEvent(
            ticker="aapl",
            timestamp=datetime(2026, 2, 3, tzinfo=UTC),
            open=100,
            high=103,
            low=99,
            close=102,
            volume=1_000_000,
            news_sentiment=0.6,
            news_count=5,
        )

        signal = await engine.predict(quote)
        latest = await engine.latest("AAPL")

        assert signal.ticker == "AAPL"
        assert signal.action in {SignalAction.BUY, SignalAction.SELL, SignalAction.HOLD}
        assert 0 <= signal.probability_up <= 1
        assert signal.latency_ms >= 0
        assert latest == signal

    asyncio.run(run())

