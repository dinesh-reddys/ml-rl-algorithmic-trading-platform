# ML & RL-Based Algorithmic Trading Platform

Historical-to-live directional movement platform for liquid equities. The repo includes leakage-free feature engineering, walk-forward ML training, drift checks, a lightweight RL trading environment, and a FastAPI signal service backed by Redis/PostgreSQL adapters.

> Research and portfolio project only. This is not financial advice and is not a production trading system.

## What It Demonstrates

- Historical-to-live pipeline for three liquid equities with OHLCV, volatility, risk, calendar, volume, and news-sentiment features.
- 45+ leakage-free features with future values isolated in explicit target columns.
- Walk-forward validation with precision, recall, F1, AUC, calibration, and population-stability drift checks.
- LightGBM-compatible model path with a portable scikit-learn fallback, plus an optional PyTorch MLP ensemble member.
- FastAPI inference service that emits confidence-filtered `BUY`, `SELL`, and `HOLD` signals.
- Redis quote/feature cache and PostgreSQL prediction logging, both with in-memory fallback for local demos.
- Optional Go quote relay under `cmd/quote_relay_go` for streaming quote events into the FastAPI service.

## Architecture

```text
market/news data
    -> data providers
    -> leakage-free feature builder
    -> walk-forward training + calibration + drift checks
    -> saved ensemble artifact
    -> FastAPI live signal engine
    -> Redis feature cache + PostgreSQL prediction log
```

Key modules:

- `src/trading_platform/features/technical.py`: OHLCV, volatility, risk, volume, calendar, and sentiment features.
- `src/trading_platform/models/train.py`: walk-forward training, metrics, calibration, drift reporting.
- `src/trading_platform/models/lightgbm_model.py`: LightGBM classifier wrapper with fallback.
- `src/trading_platform/models/torch_mlp.py`: optional PyTorch MLP directional classifier.
- `src/trading_platform/rl/environment.py`: long/flat/short trading environment for policy experiments.
- `src/trading_platform/services/signal_engine.py`: live probability-to-signal engine.
- `src/trading_platform/api/main.py`: FastAPI REST and WebSocket API.

## Quickstart

```bash
uv sync --extra dev --extra server
uv run pytest
uv run python scripts/run_live_demo.py
```

Train a demo directional ensemble on deterministic synthetic data:

```bash
uv run python scripts/train_demo.py
```

This writes:

- `artifacts/directional_ensemble.joblib`
- `artifacts/walk_forward_metrics.json`
- `artifacts/feature_columns.json`

Start the API:

```bash
uv run --extra server uvicorn trading_platform.api.main:app --reload --host 0.0.0.0 --port 8000
```

Send a quote:

```bash
curl -X POST http://localhost:8000/quotes \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "AAPL",
    "open": 190.0,
    "high": 192.4,
    "low": 189.5,
    "close": 191.8,
    "volume": 34000000,
    "news_sentiment": 0.35,
    "news_count": 6
  }'
```

Run the full service stack:

```bash
docker compose up --build
```

## Optional ML Extras

Install LightGBM and PyTorch support when you want the full ensemble path:

```bash
uv sync --extra dev --extra server --extra ml
```

`TorchMLPDirectionalModel` is intentionally optional because PyTorch installs are platform-specific and heavy. The rest of the pipeline remains runnable without it.

## Optional Go Quote Relay

With the API running:

```bash
cd cmd/quote_relay_go
go run . -ticker AAPL -endpoint http://localhost:8000/quotes
```

The relay publishes deterministic quote ticks into FastAPI and prints returned signals.

## API

- `GET /health`: service status, configured symbols, model-loaded flag.
- `POST /quotes`: append a live quote and return a signal.
- `POST /predict`: same signal engine, wrapped in a prediction request object.
- `GET /signals/latest/{ticker}`: fetch the latest logged signal.
- `WS /ws/signals`: send quote JSON messages and receive signal JSON responses.

## Resume Mapping

This implementation backs the resume claim:

- Historical-to-live forecasting pipeline: `data/`, `features/`, `scripts/train_demo.py`.
- 45+ leakage-free technical/risk/NLP features: `features/technical.py`, `features/sentiment.py`.
- PyTorch/LightGBM ensemble: `models/torch_mlp.py`, `models/lightgbm_model.py`, `models/ensemble.py`.
- Walk-forward validation, calibration, AUC/F1, drift checks: `models/train.py`, `models/drift.py`.
- FastAPI live signal engine with Redis/Postgres: `api/main.py`, `services/signal_engine.py`, `storage/`.
- Go/FastAPI streaming path: `cmd/quote_relay_go`.

## Notes

The default data provider is synthetic so the repo is reproducible without broker credentials or paid news feeds. Real providers can be added behind `MarketDataProvider` in `src/trading_platform/data/providers.py`.

