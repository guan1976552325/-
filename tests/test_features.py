import numpy as np
import pandas as pd

from crypto_quant.features import FEATURE_COLUMNS, TARGETS, make_features, make_labels


def candles(n=800):
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_price = close * (1 + rng.normal(0, 0.0005, n))
    high = np.maximum(open_price, close) * 1.001
    low = np.minimum(open_price, close) * 0.999
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "open": open_price, "high": high, "low": low,
        "close": close, "volume": rng.uniform(10, 100, n),
    })


def test_features_are_finite_after_warmup():
    result = make_features(candles())
    assert list(result.columns) == FEATURE_COLUMNS
    assert result.dropna().shape[0] > 700
    assert np.isfinite(result.dropna().to_numpy()).all()


def test_two_targets_have_distinct_definitions():
    data = candles(20)
    color = make_labels(data, "next_candle_color")
    forward = make_labels(data, "forward_5m_return")
    assert pd.isna(color.iloc[-1]) and pd.isna(forward.iloc[-1])
    assert color.iloc[0] == int(data.close.iloc[1] > data.open.iloc[1])
    assert forward.iloc[0] == int(data.close.iloc[1] > data.close.iloc[0])
    assert set(TARGETS) == {"next_candle_color", "forward_5m_return"}
