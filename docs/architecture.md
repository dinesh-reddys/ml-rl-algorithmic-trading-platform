# Architecture

## Data Flow

1. `MarketDataProvider` loads OHLCV and news sentiment data from CSV, synthetic generation, or an optional yfinance adapter.
2. `build_feature_frame` creates same-day and trailing-window features only; labels are stored separately as future target columns.
3. `train_walk_forward_ensemble` evaluates expanding-window folds and records accuracy, precision, recall, F1, AUC, and PSI drift checks.
4. `ProbabilityEnsemble` combines calibrated model probabilities and saves a portable joblib artifact.
5. `SignalEngine` loads the artifact, aligns live features, and converts probabilities into `BUY`, `SELL`, or `HOLD`.
6. `RedisFeatureCache` keeps recent quote context and `PostgresPredictionStore` logs predictions. Both adapters degrade to in-memory implementations for local demos.

## Leakage Controls

- Rolling features use current and historical rows only.
- Next-session return is stored in `future_return_1d`.
- Directional label is stored in `target_next_session_up`.
- `get_feature_columns` excludes dates, raw identifiers, target columns, and timestamps.
- Walk-forward validation preserves temporal order.

## Latency Path

The live signal path is intentionally narrow:

```text
QuoteEvent -> cache append -> latest feature row -> model probability -> threshold action -> store prediction
```

For local demos the heuristic fallback usually returns in a few milliseconds. In production-style deployments, Redis and Postgres should be colocated with the API and the trained artifact should be loaded once at startup.

