import csv
import json
from argparse import Namespace

import ccxt
import numpy as np
import pandas as pd
import pytest

from crypto_quant import cli, data, model
from crypto_quant.features import make_features, make_labels
from test_model import sample_candles


def test_download_freezes_the_bar_boundary_before_the_first_request(monkeypatch):
    now = pd.Timestamp("2026-12-05 11:31:38Z")
    boundary = now.floor("5min")
    step = 300_000
    end = int(boundary.timestamp() * 1000)
    calls = []

    class Exchange:
        urls = {"api": {}}

        def parse_timeframe(self, timeframe):
            return 300

        def milliseconds(self):
            return int(now.timestamp() * 1000)

        def public_get_time(self):
            calls.append("time")
            return {"serverTime": self.milliseconds()}

        def public_get_klines(self, params):
            calls.append(params)
            start = ((params["startTime"] + step - 1) // step) * step
            times = range(start, min(end, start + (params["limit"] - 1) * step) + 1, step)
            rows = [[t, "10", "12", "9", "11", "2", t + step - 1] for t in times]
            # Even an out-of-range response cannot leak a still-open candle.
            return rows + [[end, "20", "22", "19", "21", "2", end + step - 1]]

    monkeypatch.setattr(ccxt, "binance", lambda config: Exchange())
    result = data.fetch_binance_ohlcv(limit=1001)
    assert calls[0] == "time"
    assert len(calls) == 3
    assert all(p["endTime"] == end - 1 for p in calls[1:])
    assert len(result) == 1001
    assert result.timestamp.iloc[-1] == boundary - pd.Timedelta(minutes=5)


def test_flat_and_missing_future_do_not_count_as_down():
    candles = sample_candles(3)
    candles.loc[1, ["open", "close"]] = candles.loc[0, "close"]
    for target in model.TARGETS:
        labels = make_labels(candles, target)
        assert pd.isna(labels.iloc[0])
        assert pd.isna(labels.iloc[-1])


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_cached_inputs_exclude_partial_candles_in_any_pandas_unit(unit):
    bars = sample_candles(3)
    bars["timestamp"] = bars.timestamp.dt.as_unit(unit)
    cutoff = bars.timestamp.iloc[1] + pd.Timedelta(minutes=1)
    assert data.closed_5m_history(bars, cutoff).timestamp.tolist() == [bars.timestamp.iloc[0]]
    assert len(data.closed_5m_history(bars, bars.timestamp.iloc[2])) == 2


def test_higher_timeframe_features_are_identical_before_and_after_appending_future_bars():
    bars = sample_candles(150)
    past = make_features(bars.iloc[:113]).iloc[-1]
    pd.testing.assert_series_equal(past, make_features(bars).iloc[112])


def test_majority_prediction_is_fixed_before_test_labels_are_known():
    metrics = model._metrics([0, 0, 1], [.2, .4, .6], [.7, .7, .7])
    assert metrics["majority_class_baseline_accuracy"] == pytest.approx(1 / 3)
    assert metrics["baseline_brier_score"] == pytest.approx((.7**2 * 2 + .3**2) / 3)
    one_class = model._metrics([0, 0], [.1, .1], [.7, .7])
    assert one_class["accuracy"] == 1 and one_class["roc_auc"] is None


def oof(probabilities, opens, closes):
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(opens), freq="5min", tz="UTC"),
        "probability": probabilities, "next_open": opens, "next_close": closes,
        "forward_return": np.asarray(closes) / np.asarray(opens) - 1,
    })


def test_down_signal_leaves_spot_in_cash():
    signals = oof([.1, .2], [100, 90], [90, 80])
    report = model._consensus_backtest(signals, signals, 10, 5, 1000)
    assert report["trades"] == 0
    assert report["total_net_return"] == 0
    assert report["max_drawdown"] == 0


def test_adjacent_up_signals_pay_for_one_round_trip_and_include_first_loss():
    signals = oof([.8, .8, .1], [100, 89, 95], [90, 94, 2])
    report = model._consensus_backtest(signals, signals, 10, 5, 1000)
    cash_to_units = 1 / (100 * 1.0005 * 1.001)
    assert report["trades"] == 1
    assert report["total_net_return"] == pytest.approx(cash_to_units * 95 * .9995 * .999 - 1)
    assert report["gross_return"] == pytest.approx(-.05)
    assert report["max_drawdown"] == pytest.approx(cash_to_units * 90 - 1)


def test_no_labels_removed_from_the_backtest_using_tomorrows_move(tmp_path):
    bars = sample_candles(1100)
    r = model.run_multi_symbol_research({"BTC/USDT": bars}, model_name="logistic",
                                        folds=2, min_move_bps=2, model_dir=tmp_path)
    symbol = r["symbols"]["BTC/USDT"]
    for target in symbol["targets"].values():
        metrics = target["ensemble"]["walk_forward_metrics"]
        assert metrics["test_samples"] < metrics["test_bars"]
        assert metrics["test_bars"] == symbol["consensus_paper_backtest"]["evaluated_bars"]
    pred = model.predict_latest_from_artifacts(bars, "BTC/USDT", tmp_path)
    assert pred["paper_action"] == "NO_TRADE"
    bars.loc[bars.index[-1], ["open", "high", "low"]] = bars.close.iloc[-1]
    with pytest.raises(ValueError, match="latest"):
        model.predict_latest_from_artifacts(bars, "BTC/USDT", tmp_path)


def test_history_cannot_bridge_a_missing_five_minute_bar(tmp_path):
    bars = sample_candles(900).drop(index=650)
    with pytest.raises(ValueError, match="5-minute"):
        model.run_multi_symbol_research({"BTC/USDT": bars}, model_name="logistic",
                                        folds=2, model_dir=tmp_path)


def test_research_and_paper_use_same_model_history_and_validation(tmp_path):
    bars = sample_candles(900)
    report = model.run_multi_symbol_research({"BTC/USDT": bars}, model_name="logistic",
                                             folds=2, model_dir=tmp_path)["symbols"]["BTC/USDT"]
    pred = model.predict_latest_from_artifacts(bars, "BTC/USDT", tmp_path)
    for t in model.TARGETS:
        assert pred[t]["up_probability"] == pytest.approx(report["targets"][t]["ensemble"]["latest_up_probability"])
    with pytest.raises(ValueError, match="need history"):
        model.predict_latest_from_artifacts(bars.iloc[-300:], "BTC/USDT", tmp_path)
    with pytest.raises(ValueError, match="after this prediction"):
        model.predict_latest_from_artifacts(bars.iloc[:-1], "BTC/USDT", tmp_path)
    path = tmp_path / "BTCUSDT__paper.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "validation_id": "different-run"}))
    with pytest.raises(ValueError, match="do not match validation"):
        model.predict_latest_from_artifacts(bars, "BTC/USDT", tmp_path)
    path.unlink()
    legacy = model.predict_latest_from_artifacts(bars, "BTC/USDT", tmp_path)
    assert (legacy["validation_status"], legacy["paper_action"]) == ("UNVERIFIED", "NO_TRADE")


def test_gate_requires_both_targets_to_beat_past_priors_and_cash():
    metrics = {"test_samples": 100, "accuracy": .55, "majority_class_baseline_accuracy": .5,
               "brier_score": .23, "baseline_brier_score": .25}
    targets = {t: {"ensemble": {"walk_forward_metrics": dict(metrics)}} for t in model.TARGETS}
    paper = {"trades": 2, "total_net_return": .01}
    assert model._paper_gate(targets, paper)["eligible"]
    targets[model.TARGETS[1]]["ensemble"]["walk_forward_metrics"]["brier_score"] = .25
    assert not model._paper_gate(targets, paper)["eligible"]
    assert "spot_net_return" in model._paper_gate(targets, {**paper, "total_net_return": 0})["failed_checks"]


def test_paper_restart_preserves_legacy_rows_and_skips_expired_windows(tmp_path, monkeypatch):
    log = tmp_path / "paper.csv"
    log.write_text("symbol,candle_timestamp,consensus\nBTC/USDT,2024-01-01T00:00:00+00:00,DOWN\n")
    observed = pd.Timestamp.now(tz="UTC")
    window = observed - pd.Timedelta(minutes=1)
    bar = window - data.FIVE_MINUTES
    monkeypatch.setattr(cli, "_paper_history", lambda *args: pd.DataFrame({"timestamp": [bar]}))
    pred = {t: {"up_probability": .3, "signal": "DOWN"} for t in model.TARGETS}
    pred.update(consensus="DOWN", validation_status="FAIL", validation_id="run", min_move_bps=0, paper_action="NO_TRADE",
                candle_timestamp=bar.isoformat(), target_open_time=window.isoformat(),
                target_close_time=(window + data.FIVE_MINUTES).isoformat())
    monkeypatch.setattr(cli, "predict_latest_from_artifacts", lambda *args: pred)
    args = Namespace(poll_seconds=15, symbols=["BTC/USDT"], model_dir=tmp_path, log=log, once=True)
    cli._run_paper(args)
    cli._run_paper(args)
    pred["candle_timestamp"] = (bar - data.FIVE_MINUTES).isoformat()
    pred["target_close_time"] = window.isoformat()
    with pytest.raises(RuntimeError, match="No current forecast"):
        cli._run_paper(args)
    with log.open(newline="") as f:
        old, new = list(csv.DictReader(f))
    assert old["validation_status"] == "UNVERIFIED" and old["consensus"] == "DOWN"
    assert new["paper_action"] == "NO_TRADE"
    assert pd.Timestamp(new["target_open_time"]) <= pd.Timestamp(new["observed_at"]) < pd.Timestamp(new["target_close_time"])
