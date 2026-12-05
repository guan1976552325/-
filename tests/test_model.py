import numpy as np
import pandas as pd

from crypto_quant.model import run_direction_research


def test_research_returns_holdout_and_latest_probability():
    rng = np.random.default_rng(23)
    n = 1200
    returns = rng.normal(0.0001, 0.002, n)
    close = 100 * np.exp(np.cumsum(returns))
    candles = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "open": close * (1 + rng.normal(0, 0.0002, n)),
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close,
        "volume": rng.uniform(10, 100, n),
    })
    result = run_direction_research(candles, model_name="logistic")
    prediction = result["models"]["logistic"]["latest_prediction"]
    metrics = result["models"]["logistic"]["holdout_metrics"]
    assert 0 <= prediction["estimated_up_probability"] <= 1
    assert prediction["signal"] in {"UP", "DOWN", "NO_CLEAR_EDGE"}
    assert metrics["test_samples"] > 0
    assert "majority_class_baseline_accuracy" in metrics
