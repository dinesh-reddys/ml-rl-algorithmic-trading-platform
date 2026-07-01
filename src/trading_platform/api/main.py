from __future__ import annotations

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from trading_platform.config import get_settings
from trading_platform.schemas import HealthResponse, PredictionRequest, QuoteEvent, SignalResponse
from trading_platform.services.signal_engine import SignalEngine, SignalThresholds
from trading_platform.storage.cache import build_feature_cache
from trading_platform.storage.postgres import build_prediction_store

settings = get_settings()
cache = build_feature_cache(settings.redis_url, settings.max_feature_cache_rows)
store = build_prediction_store(settings.postgres_dsn)
engine = SignalEngine.from_artifact(
    settings.model_artifact_path,
    cache=cache,
    store=store,
    thresholds=SignalThresholds(buy=settings.buy_threshold, sell=settings.sell_threshold),
)

app = FastAPI(
    title="ML/RL Algorithmic Trading Signal Engine",
    version="0.1.0",
    description="FastAPI service for calibrated directional movement probabilities and confidence-filtered Buy/Sell/Hold signals.",
)


@app.on_event("startup")
async def startup() -> None:
    try:
        await store.initialize()
    except Exception:
        # Local demo mode can run without Postgres; predictions remain in memory.
        pass


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        environment=settings.app_env,
        model_loaded=engine.model is not None,
        symbols=settings.symbols,
    )


@app.post("/predict", response_model=SignalResponse)
async def predict(request: PredictionRequest) -> SignalResponse:
    return await engine.predict(request.quote)


@app.post("/quotes", response_model=SignalResponse)
async def quote_to_signal(quote: QuoteEvent) -> SignalResponse:
    return await engine.predict(quote)


@app.get("/signals/latest/{ticker}", response_model=SignalResponse)
async def latest_signal(ticker: str) -> SignalResponse:
    signal = await engine.latest(ticker)
    if signal is None:
        raise HTTPException(status_code=404, detail=f"No signal found for {ticker.upper()}")
    return signal


@app.websocket("/ws/signals")
async def signal_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            quote = QuoteEvent(**payload)
            signal = await engine.predict(quote)
            await websocket.send_json(signal.model_dump(mode="json"))
    except WebSocketDisconnect:
        return

