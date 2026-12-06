import sqlite3

import ccxt
import numpy as np
import pandas as pd
import pytest

from crypto_quant import cli, data
from crypto_quant.features import fit_regime_thresholds, make_features, make_market_regimes
from crypto_quant.ledger import _observed_sample_days, build_forward_report, record_predictions, score_pending_predictions
from crypto_quant.model import _metrics


def sample_candles(n=900, seed=17):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_price = close * (1 + rng.normal(0, 0.0005, n))
    high = np.maximum(open_price, close) * 1.001
    low = np.minimum(open_price, close) * 0.999
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "open": open_price, "high": high, "low": low,
        "close": close, "volume": rng.uniform(10, 100, n),
    })


@pytest.mark.parametrize("string_timestamp", [False, True])
def test_binance_download_normalizes_integer_and_string_timestamps(monkeypatch, string_timestamp):
    now = pd.Timestamp("2026-12-05 11:31:38Z")
    boundary = now.floor("5min")
    interval = 300_000
    start = int((boundary - pd.Timedelta(minutes=500)).timestamp() * 1000)

    class Exchange:
        urls = {"api": {}}

        def parse_timeframe(self, timeframe):
            return 300

        def public_get_time(self):
            return {"serverTime": int(now.timestamp() * 1000)}

        def public_get_klines(self, params):
            rows = []
            for i in range(params["limit"]):
                timestamp = start + i * interval
                value = str(timestamp) if string_timestamp else timestamp
                rows.append([value, "100", "102", "99", "101", "5"])
            return rows

    monkeypatch.setattr(ccxt, "binance", lambda config: Exchange())
    result = data.fetch_binance_ohlcv(limit=100)
    assert len(result) == 100
    assert result.timestamp.iloc[0] == boundary - pd.Timedelta(minutes=500)
    assert result.timestamp.iloc[-1] == boundary - pd.Timedelta(minutes=5)


def test_market_regimes_use_training_only_thresholds():
    features = make_features(sample_candles())
    train = features.iloc[:600]
    thresholds = fit_regime_thresholds(train)
    regimes = make_market_regimes(features.iloc[600:], thresholds)
    assert set(regimes.trend_regime).issubset({"UP", "DOWN", "RANGE", "UNKNOWN"})
    assert set(regimes.volatility_regime).issubset({"LOW", "MID", "HIGH", "UNKNOWN"})
    assert set(regimes.market_regime).issubset({
        "UP_LOW", "UP_MID", "UP_HIGH",
        "DOWN_LOW", "DOWN_MID", "DOWN_HIGH",
        "RANGE_LOW", "RANGE_MID", "RANGE_HIGH", "UNKNOWN",
    })
    changed_future = features.iloc[600:].copy()
    changed_future["volatility_48"] = 999
    assert fit_regime_thresholds(train) == thresholds
    assert make_market_regimes(changed_future, thresholds).volatility_regime.eq("HIGH").all()


def _prediction_row(symbol, target, model, candle_time, target_time, market_regime="UP_LOW"):
    return {
        "symbol": symbol,
        "target": target,
        "model": model,
        "model_version": "frozen-v1",
        "validation_id": "frozen-v1",
        "observed_at": (candle_time + data.FIVE_MINUTES).isoformat(),
        "candle_timestamp": candle_time.isoformat(),
        "target_open_time": target_time.isoformat(),
        "target_close_time": (target_time + data.FIVE_MINUTES).isoformat(),
        "seconds_after_source_close": 1.0,
        "probability_up": 0.7,
        "predicted_direction": "UP",
        "signal": "UP",
        "baseline_probability_up": 0.4,
        "baseline_direction": "DOWN",
        "training_up_rate": 0.5,
        "trend_regime": "UP",
        "volatility_regime": "LOW",
        "market_regime": market_regime,
        "min_move_bps": 0.0,
        "training_data_hash": "a" * 64,
        "prediction_data_hash": "b" * 64,
        "code_version": "0.3.1",
    }


def test_sqlite_ledger_deduplicates_and_scores_each_target_independently(tmp_path):
    path = tmp_path / "predictions.sqlite"
    source_time = pd.Timestamp("2026-12-05T11:25:00Z")
    target_time = source_time + data.FIVE_MINUTES
    rows = [
        _prediction_row("BTC/USDT", "next_candle_color", "ensemble", source_time, target_time),
        _prediction_row("BTC/USDT", "forward_5m_return", "ensemble", source_time, target_time),
    ]
    assert record_predictions(path, rows) == 2
    assert record_predictions(path, rows) == 0

    with sqlite3.connect(path) as connection:
        connection.execute(
            """UPDATE predictions SET actual_direction='UP', actual_label=1,
               is_correct=1, scored_at='already-scored'
               WHERE target='next_candle_color'"""
        )

    candles = pd.DataFrame({
        "timestamp": [source_time, target_time],
        "open": [100.0, 102.0],
        "high": [102.0, 104.0],
        "low": [99.0, 101.0],
        "close": [101.0, 103.0],
        "volume": [10.0, 12.0],
    })
    assert score_pending_predictions(path, "BTC/USDT", candles.iloc[:1]) == 0
    assert score_pending_predictions(path, "BTC/USDT", candles) == 1
    with sqlite3.connect(path) as connection:
        actuals = dict(connection.execute(
            "SELECT target, actual_direction FROM predictions"
        ).fetchall())
    assert actuals == {
        "next_candle_color": "UP",
        "forward_5m_return": "UP",
    }


def test_forward_report_has_symbol_target_model_month_and_regime_groups(tmp_path):
    path = tmp_path / "predictions.sqlite"
    start = pd.Timestamp("2026-11-01T00:00:00Z")
    candles = pd.DataFrame({
        "timestamp": pd.date_range(start, periods=41, freq="5min"),
        "open": [100.0] * 41,
        "high": [102.0] * 41,
        "low": [99.0] * 41,
        "close": [101.0] * 41,
        "volume": [10.0] * 41,
    })
    rows = [
        _prediction_row(
            "BTC/USDT", "next_candle_color", "ensemble",
            candles.timestamp.iloc[i], candles.timestamp.iloc[i + 1],
        )
        for i in range(40)
    ]
    second_version = [
        {
            **row,
            "model_version": "frozen-v2",
            "validation_id": "frozen-v2",
            "observed_at": (candles.timestamp.iloc[i + 1] + pd.Timedelta(seconds=1)).isoformat(),
            "probability_up": 0.3,
            "predicted_direction": "DOWN",
            "signal": "DOWN",
        }
        for i, row in enumerate(rows)
    ]
    all_rows = rows + second_version
    assert record_predictions(path, all_rows) == 80
    assert score_pending_predictions(path, "BTC/USDT", candles) == 80

    output = tmp_path / "forward_report.json"
    report = build_forward_report(path, output)
    assert output.exists()
    assert report["primary_target"] == "next_candle_color"
    acceptance = report["acceptance_by_symbol"]["BTC/USDT"]
    assert acceptance["status"] == "INSUFFICIENT_DATA"
    assert acceptance["latest_model_version"] == "frozen-v2"
    assert set(acceptance["by_model_version"]) == {"frozen-v1", "frozen-v2"}
    assert len(report["model_lineage"]) == 2
    assert any(item["grouping"] == "month_and_regime" for item in report["stratified_metrics"])
    overall = [
        item for item in report["stratified_metrics"]
        if item["grouping"] == "overall" and item["symbol"] == "BTC/USDT"
    ]
    assert {item["model_version"] for item in overall} == {"frozen-v1", "frozen-v2"}
    assert {item["test_samples"] for item in overall} == {40}
    good_version = next(item for item in overall if item["model_version"] == "frozen-v1")
    assert good_version["accuracy_delta"] == pytest.approx(1.0)
    assert good_version["brier_improvement"] == pytest.approx(0.27)


def test_metrics_include_paired_confidence_intervals_and_calibration():
    y = np.array([1, 0] * 40)
    p = np.array([0.8, 0.2] * 40)
    baseline = np.full(80, 0.2)
    metrics = _metrics(y, p, baseline)
    assert metrics["accuracy"] == 1.0
    assert metrics["accuracy_delta"] == 0.5
    assert metrics["accuracy_delta_ci_95"][0] > 0
    assert metrics["brier_improvement"] > 0
    assert metrics["brier_improvement_ci_95"][0] > 0
    assert metrics["calibration_error_improvement"] > 0
    assert metrics["calibration_error_improvement_ci_95"][0] > 0


def test_cli_exposes_research_predict_and_report_only():
    parser = cli.build_parser()
    assert parser.parse_args(["predict", "--once"]).command == "predict"
    assert parser.parse_args(["report"]).command == "report"
    with pytest.raises(SystemExit):
        parser.parse_args(["paper", "--once"])


def test_observed_sample_days_does_not_count_gaps_as_forward_evidence():
    sparse = pd.DataFrame({
        "target_close_time": [
            "2026-11-01T00:05:00Z",
            "2026-11-30T00:05:00Z",
        ]
    })
    assert _observed_sample_days(sparse) == 2
