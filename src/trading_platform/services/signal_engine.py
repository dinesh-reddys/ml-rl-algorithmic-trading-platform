from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trading_platform.features.technical import build_feature_frame, get_feature_columns
from trading_platform.models.ensemble import HeuristicProbabilityModel, ProbabilityEnsemble
from trading_platform.schemas import QuoteEvent, SignalAction, SignalResponse
from trading_platform.storage.cache import FeatureCache, InMemoryFeatureCache
from trading_platform.storage.postgres import InMemoryPredictionStore, PredictionStore


@dataclass
class SignalThresholds:
    buy: float = 0.62
    sell: float = 0.38


class SignalEngine:
    def __init__(
        self,
        model: ProbabilityEnsemble | None = None,
        cache: FeatureCache | None = None,
        store: PredictionStore | None = None,
        thresholds: SignalThresholds | None = None,
        feature_window: int = 260,
    ) -> None:
        self.model = model
        self.cache = cache or InMemoryFeatureCache(max_rows=feature_window)
        self.store = store or InMemoryPredictionStore()
        self.thresholds = thresholds or SignalThresholds()
        self.feature_window = feature_window
        self.model_version = model.model_version if model else "heuristic-live-v1"

    @classmethod
    def from_artifact(
        cls,
        artifact_path: str | Path,
        cache: FeatureCache | None = None,
        store: PredictionStore | None = None,
        thresholds: SignalThresholds | None = None,
    ) -> SignalEngine:
        path = Path(artifact_path)
        model = ProbabilityEnsemble.load(path) if path.exists() else None
        return cls(model=model, cache=cache, store=store, thresholds=thresholds)

    async def predict(self, quote: QuoteEvent) -> SignalResponse:
        started = time.perf_counter()
        payload = quote.model_dump(mode="json")
        payload["date"] = quote.timestamp
        await self.cache.append_quote(quote.ticker, payload)

        history = await self.cache.get_quotes(quote.ticker, self.feature_window)
        feature_frame = self._history_to_features(history)
        latest = feature_frame.iloc[[-1]]
        feature_columns = self._feature_columns(feature_frame)
        probability_up = float(self._predict_probability(latest, feature_columns))
        action = self._action(probability_up)
        confidence = abs(probability_up - 0.5) * 2
        latency_ms = (time.perf_counter() - started) * 1000

        signal = SignalResponse(
            ticker=quote.ticker,
            timestamp=quote.timestamp,
            action=action,
            probability_up=round(probability_up, 6),
            confidence=round(confidence, 6),
            latency_ms=round(latency_ms, 3),
            model_version=self.model_version,
            features_used=feature_columns,
            reason=self._reason(action, probability_up),
        )
        await self.store.write_prediction(signal)
        return signal

    async def latest(self, ticker: str) -> SignalResponse | None:
        return await self.store.latest(ticker)

    def _history_to_features(self, history: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(history)
        if "timestamp" in frame and "date" not in frame:
            frame["date"] = frame["timestamp"]
        feature_frame = build_feature_frame(frame)
        return feature_frame.ffill().fillna(0.0)

    def _feature_columns(self, feature_frame: pd.DataFrame) -> list[str]:
        if self.model is not None:
            return self.model.feature_columns
        return get_feature_columns(feature_frame)

    def _predict_probability(self, latest: pd.DataFrame, feature_columns: list[str]) -> float:
        aligned = latest.reindex(columns=feature_columns, fill_value=0.0)
        if self.model is not None:
            return self.model.predict_proba(aligned)[0, 1]
        fallback = HeuristicProbabilityModel(feature_columns=feature_columns)
        return fallback.predict_proba(aligned)[0, 1]

    def _action(self, probability_up: float) -> SignalAction:
        if probability_up >= self.thresholds.buy:
            return SignalAction.BUY
        if probability_up <= self.thresholds.sell:
            return SignalAction.SELL
        return SignalAction.HOLD

    def _reason(self, action: SignalAction, probability_up: float) -> str:
        if action == SignalAction.BUY:
            return f"Probability {probability_up:.2%} is above buy threshold {self.thresholds.buy:.2%}."
        if action == SignalAction.SELL:
            return f"Probability {probability_up:.2%} is below sell threshold {self.thresholds.sell:.2%}."
        return "Prediction is inside confidence band, so the engine holds."

