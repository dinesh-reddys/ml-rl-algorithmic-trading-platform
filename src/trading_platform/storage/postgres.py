from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from trading_platform.schemas import SignalResponse


class PredictionStore(Protocol):
    async def initialize(self) -> None:
        ...

    async def write_prediction(self, signal: SignalResponse) -> None:
        ...

    async def latest(self, ticker: str) -> SignalResponse | None:
        ...


@dataclass
class InMemoryPredictionStore:
    _latest: dict[str, SignalResponse] = field(default_factory=dict)

    async def initialize(self) -> None:
        return None

    async def write_prediction(self, signal: SignalResponse) -> None:
        self._latest[signal.ticker.upper()] = signal

    async def latest(self, ticker: str) -> SignalResponse | None:
        return self._latest.get(ticker.upper())


class PostgresPredictionStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.pool = None

    async def initialize(self) -> None:
        try:
            import asyncpg
        except ImportError as exc:
            raise RuntimeError("Install the server extra to use PostgresPredictionStore") from exc

        self.pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=4)
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id BIGSERIAL PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    ts TIMESTAMPTZ NOT NULL,
                    action TEXT NOT NULL,
                    probability_up DOUBLE PRECISION NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    latency_ms DOUBLE PRECISION NOT NULL,
                    model_version TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    features_used TEXT[] NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT now()
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_ticker_ts
                    ON predictions (ticker, ts DESC);
                """
            )

    async def write_prediction(self, signal: SignalResponse) -> None:
        if self.pool is None:
            await self.initialize()
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO predictions (
                    ticker, ts, action, probability_up, confidence, latency_ms,
                    model_version, reason, features_used
                )
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                """,
                signal.ticker,
                signal.timestamp,
                signal.action.value,
                signal.probability_up,
                signal.confidence,
                signal.latency_ms,
                signal.model_version,
                signal.reason,
                signal.features_used,
            )

    async def latest(self, ticker: str) -> SignalResponse | None:
        if self.pool is None:
            await self.initialize()
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT ticker, ts, action, probability_up, confidence, latency_ms,
                       model_version, reason, features_used
                FROM predictions
                WHERE ticker = $1
                ORDER BY ts DESC
                LIMIT 1
                """,
                ticker.upper(),
            )
        if row is None:
            return None
        from trading_platform.schemas import SignalAction

        return SignalResponse(
            ticker=row["ticker"],
            timestamp=row["ts"],
            action=SignalAction(row["action"]),
            probability_up=row["probability_up"],
            confidence=row["confidence"],
            latency_ms=row["latency_ms"],
            model_version=row["model_version"],
            reason=row["reason"],
            features_used=list(row["features_used"]),
        )


@dataclass
class ResilientPredictionStore:
    primary: PredictionStore
    fallback: InMemoryPredictionStore = field(default_factory=InMemoryPredictionStore)
    _primary_available: bool = True

    async def initialize(self) -> None:
        if not self._primary_available:
            return await self.fallback.initialize()
        try:
            await self.primary.initialize()
        except Exception:
            self._primary_available = False
            await self.fallback.initialize()

    async def write_prediction(self, signal: SignalResponse) -> None:
        if self._primary_available:
            try:
                await self.primary.write_prediction(signal)
                return
            except Exception:
                self._primary_available = False
        await self.fallback.write_prediction(signal)

    async def latest(self, ticker: str) -> SignalResponse | None:
        if self._primary_available:
            try:
                signal = await self.primary.latest(ticker)
                if signal is not None:
                    return signal
            except Exception:
                self._primary_available = False
        return await self.fallback.latest(ticker)


def build_prediction_store(dsn: str) -> PredictionStore:
    try:
        import asyncpg  # noqa: F401

        return ResilientPredictionStore(primary=PostgresPredictionStore(dsn))
    except ImportError:
        return InMemoryPredictionStore()
