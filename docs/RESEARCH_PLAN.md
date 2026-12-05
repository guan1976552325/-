# CryptoQuantLab — 5-minute direction research

## Target
Estimate whether the next completed 5-minute BTC/USDT spot candle closes above or below the current completed candle close. This is a direction classification task, not an exact price forecast.

## Initial data and features
- Binance public spot OHLCV candles, 5m.
- Past returns, EMA gaps, RSI, realized volatility, candle range/body/location, volume change/z-score, and time-of-day/week cycles.
- Features are causal: each row uses only the current and earlier completed candles.
- The currently forming candle is excluded from downloads.

## Models
- Logistic regression with standardization and balanced classes.
- Histogram gradient boosting.
- A chronological holdout, with a one-row purge at the split to prevent a training label from reaching into the test period.
- Report majority-class baseline, accuracy, balanced accuracy, Brier score, and ROC AUC where defined.

## Decision rule
- UP if estimated up probability >= 0.55.
- DOWN if estimated up probability <= 0.45.
- Otherwise NO_CLEAR_EDGE.
- The probability is a model score and may be uncalibrated. Do not treat it as a reliable confidence level until calibration is tested.

## Next research requirements
1. Add walk-forward validation and probability calibration.
2. Add benchmark comparisons and fee/slippage-aware trade simulation.
3. Add order-book/trade-flow features from historical data before claiming microstructure coverage.
4. Evaluate multiple market regimes and assets without tuning on the final test set.

## Safety
This project downloads public market data only. It has no API-key support for private account access and places no orders. Backtests and predictions are research outputs, not promises of profit.
