"""Causal features calculated only from the current and past completed candles."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
    "ema_gap_6_24", "ema_gap_12_48", "rsi_14",
    "volatility_12", "volatility_48", "range_pct", "body_pct",
    "close_location", "volume_change", "volume_z_48",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]


def make_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Create features for predicting the next candle from a completed candle."""
    data = candles.copy()
    timestamp = pd.to_datetime(data["timestamp"], utc=True)
    close = pd.to_numeric(data["close"], errors="coerce").astype("float64")
    high = pd.to_numeric(data["high"], errors="coerce").astype("float64")
    low = pd.to_numeric(data["low"], errors="coerce").astype("float64")
    open_price = pd.to_numeric(data["open"], errors="coerce").astype("float64")
    volume = pd.to_numeric(data["volume"], errors="coerce").astype("float64")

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
    weekday = timestamp.dt.dayofweek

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
    features["volume_z_48"] = (volume - volume.rolling(48).mean()) / volume_std.replace(0, np.nan)
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)

    return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def make_labels(candles: pd.DataFrame, min_move_bps: float = 0.0) -> pd.Series:
    """Label next-candle direction; optionally omit moves inside a neutral band."""
    if min_move_bps < 0:
        raise ValueError("min_move_bps cannot be negative")
    close = pd.to_numeric(candles["close"], errors="coerce").astype("float64")
    next_return = close.shift(-1) / close - 1.0
    threshold = min_move_bps / 10_000.0
    labels = pd.Series(np.nan, index=candles.index, name="target")
    labels.loc[next_return > threshold] = 1.0
    labels.loc[next_return < -threshold] = 0.0
    if min_move_bps == 0:
        labels.loc[next_return == 0] = 0.0
    return labels
