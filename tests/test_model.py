import numpy as np
import pandas as pd

from crypto_quant.model import (
    PRIMARY_TARGET,
    load_prediction_bundle,
    predict_latest_from_artifacts,
    run_multi_symbol_research,
)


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


def test_multi_asset_walk_forward_creates_frozen_auditable_models(tmp_path):
    btc = sample_candles()
    eth = sample_candles(seed=12)
    result = run_multi_symbol_research(
        {"BTC/USDT": btc, "ETH/USDT": eth},
        model_name="logistic",
        folds=3,
        model_dir=tmp_path,
        walk_forward_output=tmp_path / "walk_forward_predictions.csv",
    )
    assert result["primary_target"] == PRIMARY_TARGET
    assert result["auxiliary_targets"] == ["forward_5m_return"]
    versions = set()
    for symbol, report in result["symbols"].items():
        assert set(report["targets"]) == {"next_candle_color", "forward_5m_return"}
        assert 0 <= report["target_agreement"]["fraction"] <= 1
        assert len(report["training_data_hash"]) == 64
        versions.add(report["model_version"])
        for target, target_report in report["targets"].items():
            metrics = target_report["ensemble"]["walk_forward_metrics"]["overall"]
            assert metrics["test_samples"] > 0
            assert metrics["accuracy_delta"] is not None
            assert metrics["brier_improvement"] is not None
            assert target_report["ensemble"]["walk_forward_metrics"]["by_month"]
            assert target_report["ensemble"]["walk_forward_metrics"]["by_market_regime"]
            assert target_report["ensemble"]["walk_forward_metrics"]["by_month_and_market_regime"]
            assert target_report["ensemble"]["latest_market_regime"]["trend_regime"] in {
                "UP", "DOWN", "RANGE"
            }
    assert len(versions) == 1
    version = next(iter(versions))
    assert len(list(tmp_path.rglob("*.joblib"))) == 4
    audit = pd.read_csv(tmp_path / "walk_forward_predictions.csv")
    assert {
        "symbol", "target_name", "model", "model_version", "validation_id",
        "probability_up", "baseline_probability_up", "market_regime",
        "training_data_hash", "code_version",
    }.issubset(audit.columns)

    bundle = load_prediction_bundle(tmp_path, "BTC/USDT", version, ["logistic"])
    prediction = predict_latest_from_artifacts(btc, "BTC/USDT", model_bundle=bundle)
    assert prediction["symbol"] == "BTC/USDT"
    assert prediction["model_version"] == version
    assert prediction["combined_signal"] in {"UP", "DOWN", "MIXED"}
    assert len(prediction["training_data_hash"]) == 64
    assert len(prediction["prediction_data_hash"]) == 64
    assert prediction["market_regime"]["volatility_regime"] in {"LOW", "MID", "HIGH"}
    for target in ("next_candle_color", "forward_5m_return"):
        item = prediction[target]
        assert 0 <= item["up_probability"] <= 1
        assert 0 <= item["down_probability"] <= 1
        assert item["predicted_direction"] in {"UP", "DOWN"}
        assert set(item["model_probabilities"]) == {"logistic"}
        assert 0 <= item["baseline_probability_up"] <= 1
