"""Causal OHLCV features and forward direction labels."""
import numpy as np
import pandas as pd

from .data import FIVE_MINUTES

FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
    "ema_gap_6_24", "ema_gap_12_48", "rsi_14",
    "volatility_12", "volatility_48", "range_pct", "body_pct",
    "close_location", "volume_change", "volume_z_48",
    "ema_gap_15m_4_16", "ret_15m_1",
    "ema_gap_1h_3_12", "ret_1h_1",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]

TARGETS = ("next_candle_color", "forward_5m_return")


def _higher_timeframe_features(close, close_times, rule, fast, slow, return_period):
    series = pd.Series(close.to_numpy(), index=pd.DatetimeIndex(close_times))
    sampled = series.resample(rule, label="right", closed="right").last().dropna()
    fast_ema = sampled.ewm(span=fast, adjust=False).mean()
    slow_ema = sampled.ewm(span=slow, adjust=False).mean()
    gap = fast_ema / slow_ema - 1.0
    trend_return = sampled.pct_change(return_period)
    index = pd.DatetimeIndex(close_times)
    return (
        gap.reindex(index, method="ffill").to_numpy(),
        trend_return.reindex(index, method="ffill").to_numpy(),
    )


def make_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Build features using only information available at each 5m candle close."""
    data = candles.copy()
    timestamp = pd.to_datetime(data["timestamp"], utc=True)
    close = pd.to_numeric(data["close"], errors="coerce").astype("float64")
    high = pd.to_numeric(data["high"], errors="coerce").astype("float64")
    low = pd.to_numeric(data["low"], errors="coerce").astype("float64")
    open_price = pd.to_numeric(data["open"], errors="coerce").astype("float64")
    volume = pd.to_numeric(data["volume"], errors="coerce").astype("float64")

    close_times = timestamp + FIVE_MINUTES
    returns = close.pct_change()
    fast_ema_6 = close.ewm(span=6, adjust=False).mean()
    slow_ema_24 = close.ewm(span=24, adjust=False).mean()
    fast_ema_12 = close.ewm(span=12, adjust=False).mean()
    slow_ema_48 = close.ewm(span=48, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50)

    candle_range = (high - low).replace(0, np.nan)
    hour = timestamp.dt.hour + timestamp.dt.minute / 60.0
    weekday = timestamp.dt.day_of_week
    gap_15m, ret_15m = _higher_timeframe_features(
        close, close_times, "15min", 4, 16, 1
    )
    gap_1h, ret_1h = _higher_timeframe_features(
        close, close_times, "1h", 3, 12, 1
    )

    features = pd.DataFrame(index=data.index)
    for period in (1, 3, 6, 12, 24):
        features[f"ret_{period}"] = close.pct_change(period)
    features["ema_gap_6_24"] = fast_ema_6 / slow_ema_24 - 1
    features["ema_gap_12_48"] = fast_ema_12 / slow_ema_48 - 1
    features["rsi_14"] = rsi / 100.0
    features["volatility_12"] = returns.rolling(12).std(ddof=0)
    features["volatility_48"] = returns.rolling(48).std(ddof=0)
    features["range_pct"] = (high - low) / close
    features["body_pct"] = (close - open_price) / open_price
    features["close_location"] = ((close - low) - (high - close)) / candle_range
    features["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    volume_std = volume.rolling(48).std(ddof=0)
    features["volume_z_48"] = (
        (volume - volume.rolling(48).mean()) / volume_std.replace(0, np.nan)
    )
    features["ema_gap_15m_4_16"] = gap_15m
    features["ret_15m_1"] = ret_15m
    features["ema_gap_1h_3_12"] = gap_1h
    features["ret_1h_1"] = ret_1h
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)

    return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def make_labels(
    candles: pd.DataFrame,
    target: str = "forward_5m_return",
    min_move_bps: float = 0.0,
) -> pd.Series:
    """Label next candle body colour or next-close versus current-close direction."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of: {', '.join(TARGETS)}")
    if not np.isfinite(min_move_bps) or min_move_bps < 0:
        raise ValueError("min_move_bps must be non-negative and finite")

    open_price = pd.to_numeric(candles["open"], errors="coerce").astype("float64")
    close = pd.to_numeric(candles["close"], errors="coerce").astype("float64")
    next_open = open_price.shift(-1)
    next_close = close.shift(-1)

    if target == "next_candle_color":
        future_return = next_close / next_open - 1.0
    else:
        future_return = next_close / close - 1.0

    threshold = min_move_bps / 10_000.0
    labels = pd.Series(np.nan, index=candles.index, name="target")
    labels.loc[future_return > threshold] = 1.0
    labels.loc[future_return < -threshold] = 0.0
    times = pd.to_datetime(candles["timestamp"], utc=True)
    return labels.where(times.shift(-1) - times == FIVE_MINUTES)


REGIME_COLUMNS = ["trend_regime", "volatility_regime", "market_regime"]
TREND_THRESHOLD = 0.001


def fit_regime_thresholds(training_features: pd.DataFrame) -> dict:
    """Fit volatility cutoffs on training data only; never inspect the test window."""
    volatility = pd.to_numeric(
        training_features["volatility_48"], errors="coerce"
    ).dropna()
    if len(volatility) < 100:
        raise ValueError("At least 100 training volatility observations are required")
    return {
        "trend_threshold": TREND_THRESHOLD,
        "volatility_low": float(volatility.quantile(1 / 3)),
        "volatility_high": float(volatility.quantile(2 / 3)),
    }


def make_market_regimes(features: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Classify trend and volatility using current features and frozen past cutoffs."""
    trend_threshold = float(thresholds["trend_threshold"])
    low = float(thresholds["volatility_low"])
    high = float(thresholds["volatility_high"])
    if not (np.isfinite(trend_threshold) and trend_threshold >= 0):
        raise ValueError("Invalid trend threshold")
    if not (np.isfinite(low) and np.isfinite(high) and 0 <= low <= high):
        raise ValueError("Invalid volatility thresholds")

    trend_gap = pd.to_numeric(features["ema_gap_1h_3_12"], errors="coerce")
    volatility = pd.to_numeric(features["volatility_48"], errors="coerce")
    trend = pd.Series("RANGE", index=features.index, dtype="object")
    trend.loc[trend_gap > trend_threshold] = "UP"
    trend.loc[trend_gap < -trend_threshold] = "DOWN"
    trend.loc[~np.isfinite(trend_gap)] = "UNKNOWN"

    volatility_state = pd.Series("HIGH", index=features.index, dtype="object")
    volatility_state.loc[volatility <= low] = "LOW"
    volatility_state.loc[(volatility > low) & (volatility <= high)] = "MID"
    volatility_state.loc[~np.isfinite(volatility)] = "UNKNOWN"

    market = trend + "_" + volatility_state
    market.loc[(trend == "UNKNOWN") | (volatility_state == "UNKNOWN")] = "UNKNOWN"
    return pd.DataFrame({
        "trend_regime": trend,
        "volatility_regime": volatility_state,
        "market_regime": market,
    }, index=features.index)
