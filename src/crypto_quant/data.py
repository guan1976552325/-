"""Public market-data download and OHLCV validation."""
from pathlib import Path

import pandas as pd

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(OHLCV_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")

    data = frame[OHLCV_COLUMNS].copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("timestamp contains invalid values")

    for column in OHLCV_COLUMNS[1:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[OHLCV_COLUMNS[1:]].isna().any().any():
        raise ValueError("OHLCV values must be numeric and non-null")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    if (data["high"] < data["low"]).any():
        raise ValueError("high cannot be lower than low")
    if (data["open"] > data["high"]).any() or (data["open"] < data["low"]).any():
        raise ValueError("open must be between low and high")
    if (data["close"] > data["high"]).any() or (data["close"] < data["low"]).any():
        raise ValueError("close must be between low and high")
    if data["timestamp"].duplicated().any():
        raise ValueError("duplicate timestamps are not allowed")

    return data.sort_values("timestamp").reset_index(drop=True)


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    return validate_ohlcv(pd.read_csv(path))


def fetch_binance_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    since: str | None = None,
    limit: int = 20_000,
) -> pd.DataFrame:
    """Download completed public spot candles; no API key or order access is used."""
    if limit < 100:
        raise ValueError("limit must be at least 100 candles")

    import ccxt

    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    # Binance documents this host for unauthenticated public market-data endpoints.
    exchange.urls["api"]["public"] = "https://data-api.binance.vision/api/v3"
    interval_ms = exchange.parse_timeframe(timeframe) * 1000
    if since:
        start = pd.Timestamp(since)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        cursor = int(start.timestamp() * 1000)
    else:
        cursor = exchange.milliseconds() - limit * interval_ms

    rows = []
    while len(rows) < limit:
        batch_limit = min(1000, limit - len(rows))
        # Call the raw spot kline endpoint directly: unified fetch_ohlcv loads
        # every Binance market family (including futures), which is blocked
        # in some regions even when public spot klines are available.
        batch = [
            row[:6] for row in exchange.public_get_klines({
                "symbol": symbol.replace("/", ""),
                "interval": timeframe,
                "startTime": cursor,
                "limit": batch_limit,
            })
        ]
        if not batch:
            break
        rows.extend(batch)
        next_cursor = batch[-1][0] + interval_ms
        if next_cursor <= cursor or len(batch) < batch_limit:
            break
        cursor = next_cursor

    if not rows:
        raise RuntimeError("No candles returned; check symbol, timeframe, and date range")

    frame = pd.DataFrame(rows, columns=OHLCV_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame = frame.drop_duplicates(subset="timestamp").sort_values("timestamp")
    # Exclude the still-forming candle to avoid training on an unfinished bar.
    server_time_ms = int(exchange.public_get_time()["serverTime"])
    completed_before = server_time_ms - interval_ms
    frame = frame[frame["timestamp"].astype("int64") // 1_000_000 <= completed_before]
    if frame.empty:
        raise RuntimeError("No completed candles were returned")
    return validate_ohlcv(frame.tail(limit).reset_index(drop=True))
