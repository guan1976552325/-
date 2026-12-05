import numpy as np
import pandas as pd

from crypto_quant.model import run_multi_symbol_research


def sample_candles(n=1800, seed=11):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_price = close * (1 + rng.normal(0, 0.0004, n))
    high = np.maximum(open_price, close) * 1.001
    low = np.minimum(open_price, close) * 0.999
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "open": open_price, "high": high, "low": low, "close": close,
        "volume": rng.uniform(10, 100, n),
    })


def test_multi_asset_two_target_walk_forward(tmp_path):
    result = run_multi_symbol_research(
        {"BTC/USDT": sample_candles(), "ETH/USDT": sample_candles(seed=12)},
        model_name="logistic",
        folds=3,
        model_dir=tmp_path,
    )
    assert set(result["symbols"]) == {"BTC/USDT", "ETH/USDT"}
    for symbol in result["symbols"].values():
        assert set(symbol["targets"]) == {"next_candle_color", "forward_5m_return"}
        assert symbol["consensus_paper_backtest"]["trades"] >= 0
    assert len(list(tmp_path.glob("*.joblib"))) == 4
