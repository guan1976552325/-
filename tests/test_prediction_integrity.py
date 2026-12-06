import csv

import ccxt
import pandas as pd
import pytest

from crypto_quant import cli, data, model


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


def test_prediction_log_deduplicates_same_symbol_and_candle(tmp_path):
    path = tmp_path / "predictions.csv"
    row = {
        "symbol": "BTC/USDT",
        "observed_at": "2026-12-05T11:31:38Z",
        "candle_timestamp": "2026-12-05T11:25:00Z",
        "next_candle_color_up_probability": 0.6,
    }
    assert cli._append_prediction(path, row)
    assert not cli._append_prediction(path, row)
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1


def test_prediction_outcomes_are_scored_only_after_target_candle_closes(tmp_path):
    path = tmp_path / "predictions.csv"
    source_time = pd.Timestamp("2026-12-05T11:25:00Z")
    target_time = source_time + data.FIVE_MINUTES
    row = {
        "symbol": "BTC/USDT",
        "observed_at": "2026-12-05T11:30:02Z",
        "candle_timestamp": source_time.isoformat(),
        "target_open_time": target_time.isoformat(),
        "min_move_bps": 0,
        "next_candle_color_predicted": "UP",
        "forward_5m_return_predicted": "UP",
        "next_candle_color_actual": "",
        "next_candle_color_correct": "",
        "forward_5m_return_actual": "",
        "forward_5m_return_correct": "",
        "scored_at": "",
    }
    cli._append_prediction(path, row)
    candles = pd.DataFrame({
        "timestamp": [source_time, target_time],
        "open": [100.0, 102.0],
        "high": [102.0, 104.0],
        "low": [99.0, 101.0],
        "close": [101.0, 103.0],
        "volume": [10.0, 12.0],
    })
    assert cli._score_predictions(path, "BTC/USDT", candles) == 1
    with path.open(newline="", encoding="utf-8") as file:
        scored = next(csv.DictReader(file))
    assert scored["next_candle_color_actual"] == "UP"
    assert scored["next_candle_color_correct"] == "true"
    assert scored["forward_5m_return_actual"] == "UP"
    assert scored["forward_5m_return_correct"] == "true"
    assert scored["scored_at"]


def test_cli_exposes_prediction_not_paper_trading():
    parser = cli.build_parser()
    assert parser.parse_args(["predict", "--once"]).command == "predict"
    with pytest.raises(SystemExit):
        parser.parse_args(["paper", "--once"])
    assert not hasattr(model, "_consensus_backtest")
    assert not hasattr(model, "_paper_gate")
    assert not hasattr(model, "load_paper_manifest")
