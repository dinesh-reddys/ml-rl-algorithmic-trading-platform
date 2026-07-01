# Model Card

## Intended Use

Directional movement research for liquid equities. Outputs are probabilities and confidence-filtered signals for analysis, paper trading, and engineering demonstrations.

## Not Intended For

Autonomous live trading, investment advice, market making, or execution without human review, risk controls, and broker-side compliance.

## Training Data

The committed demo path uses deterministic synthetic OHLCV and sentiment data to avoid storing credentials or copyrighted datasets. The data provider interface supports replacing this with licensed historical market and news data.

## Features

Feature families include:

- Price returns and momentum.
- Moving-average and EMA ratios.
- Realized and downside volatility.
- ATR, true range, Bollinger z-score, drawdown.
- Volume z-scores, volume change, dollar volume.
- Sentiment moving averages, sentiment deltas, news intensity.
- Calendar seasonality.

## Validation

Walk-forward validation uses expanding train windows and fixed validation windows. Metrics include accuracy, precision, recall, F1, AUC, and population stability index drift checks.

## Limitations

Financial time series are non-stationary. Backtest results can decay quickly under regime change, transaction costs, liquidity constraints, and data-quality issues. Any real deployment needs paper-trading burn-in, monitoring, portfolio risk limits, and broker/exchange compliance review.

