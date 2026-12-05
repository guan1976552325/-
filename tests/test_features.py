import numpy as np
import pandas as pd

from crypto_quant.features import FEATURE_COLUMNS, make_features, make_labels


def candles(n=500):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(7).normal(0, 0.002, n)))
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": np.random.default_rng(8).uniform(10, 100, n),
    })


def test_features_are_finite_after_warmup():
    result = make_features(candles())
    assert list(result.columns) == FEATURE_COLUMNS
    assert result.dropna().shape[0] > 400
    assert np.isfinite(result.dropna().to_numpy()).all()


def test_label_uses_next_candle_and_last_is_unknown():
    data = candles(10)
    labels = make_labels(data)
    expected = int(data.close.iloc[1] > data.close.iloc[0])
    assert labels.iloc[0] == expected
    assert pd.isna(labels.iloc[-1])
