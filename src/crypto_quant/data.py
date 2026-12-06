"""Public market-data download and OHLCV validation."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
FIVE_MINUTES = pd.Timedelta(minutes=5)


@contextmanager
def atomic_output_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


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
    if not np.isfinite(data[OHLCV_COLUMNS[1:]].to_numpy()).all():
        raise ValueError("OHLCV values must be numeric and finite")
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
    return validate_ohlcv(pd.read_csv(path, float_precision="round_trip"))


def closed_5m_history(frame: pd.DataFrame, as_of=None) -> pd.DataFrame:
    cutoff = pd.Timestamp.now(tz="UTC") if as_of is None else pd.to_datetime(as_of, utc=True)
    data = validate_ohlcv(frame)
    data = data.loc[data["timestamp"] + FIVE_MINUTES <= cutoff].reset_index(drop=True)
    times = data["timestamp"]
    if data.empty:
        raise ValueError("No completed 5-minute candles before cutoff")
    if (times != times.dt.floor("5min")).any() or not times.diff().iloc[1:].eq(FIVE_MINUTES).all():
        raise ValueError("Expected contiguous, UTC-aligned 5-minute candles")
    return data


def fetch_binance_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    since: str | None = None,
    limit: int = 20_000,
    as_of=None,
) -> pd.DataFrame:
    """Download completed public spot candles; no API key or order access is used."""
    if limit < 100:
        raise ValueError("limit must be at least 100 candles")

    import ccxt

    exchange = ccxt.binance({
        "enableRateLimit": True,
        "requests_trust_env": True,
        "options": {"defaultType": "spot"},
    })
    # Binance documents this host for unauthenticated public market-data endpoints.
    exchange.urls["api"]["public"] = "https://data-api.binance.vision/api/v3"
    interval_ms = exchange.parse_timeframe(timeframe) * 1000
    server_ms = int(exchange.public_get_time()["serverTime"])
    if as_of is not None:
        server_ms = min(server_ms, pd.to_datetime(as_of, utc=True).value // 1_000_000)
    boundary_ms = server_ms - server_ms % interval_ms
    if since:
        cursor = pd.to_datetime(since, utc=True).value // 1_000_000
    else:
        cursor = boundary_ms - limit * interval_ms

    rows = []
    while len(rows) < limit and cursor < boundary_ms:
        batch_limit = min(1000, limit - len(rows))
        # Call the raw spot kline endpoint directly: unified fetch_ohlcv loads
        # every Binance market family (including futures), which is blocked
        # in some regions even when public spot klines are available.
        response = exchange.public_get_klines({
            "symbol": symbol.replace("/", ""),
            "interval": timeframe,
            "startTime": cursor,
            "endTime": boundary_ms - 1,
            "limit": batch_limit,
        })
        batch = [
            [int(row[0]), *row[1:6]]
            for row in response
            if cursor <= int(row[0]) and int(row[0]) + interval_ms <= boundary_ms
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
    return validate_ohlcv(frame.tail(limit).reset_index(drop=True))
