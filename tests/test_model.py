import numpy as np
import pandas as pd

from crypto_quant.model import predict_latest_from_artifacts, run_multi_symbol_research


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


def test_multi_asset_two_target_walk_forward_and_latest_prediction(tmp_path):
    btc = sample_candles()
    eth = sample_candles(seed=12)
    result = run_multi_symbol_research(
        {"BTC/USDT": btc, "ETH/USDT": eth},
        model_name="logistic",
        folds=3,
        model_dir=tmp_path,
    )
    assert set(result["symbols"]) == {"BTC/USDT", "ETH/USDT"}
    for symbol, report in result["symbols"].items():
        assert set(report["targets"]) == {"next_candle_color", "forward_5m_return"}
        assert 0 <= report["target_agreement"]["fraction"] <= 1
        assert "consensus_paper_backtest" not in report
        assert "paper_validation" not in report
        for target in report["targets"].values():
            metrics = target["ensemble"]["walk_forward_metrics"]
            assert metrics["test_samples"] > 0
            assert metrics["test_bars"] >= metrics["test_samples"]
            assert target["ensemble"]["monthly_metrics"]
    assert len(list(tmp_path.glob("*.joblib"))) == 4

    prediction = predict_latest_from_artifacts(btc, "BTC/USDT", tmp_path)
    assert prediction["symbol"] == "BTC/USDT"
    assert prediction["combined_signal"] in {"UP", "DOWN", "MIXED"}
    for target in ("next_candle_color", "forward_5m_return"):
        item = prediction[target]
        assert 0 <= item["up_probability"] <= 1
        assert 0 <= item["down_probability"] <= 1
        assert item["predicted_direction"] in {"UP", "DOWN"}
        assert "paper_action" not in item
    assert "paper_action" not in prediction
