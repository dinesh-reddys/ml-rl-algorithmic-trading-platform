from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class SignalAction(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class QuoteEvent(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=12)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    news_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    news_count: int = Field(default=0, ge=0)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class PredictionRequest(BaseModel):
    quote: QuoteEvent
    context: dict[str, Any] = Field(default_factory=dict)


class SignalResponse(BaseModel):
    ticker: str
    timestamp: datetime
    action: SignalAction
    probability_up: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0.0)
    model_version: str
    features_used: list[str]
    reason: str


class HealthResponse(BaseModel):
    status: str
    environment: str
    model_loaded: bool
    symbols: list[str]

