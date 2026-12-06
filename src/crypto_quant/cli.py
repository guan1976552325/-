"""Command line interface for five-minute crypto direction prediction."""
import argparse
import csv
import json
import time
from pathlib import Path

import pandas as pd
from filelock import FileLock

from .data import FIVE_MINUTES, atomic_output_path, closed_5m_history, fetch_binance_ohlcv, load_ohlcv_csv
from .model import (
    TARGETS,
    predict_latest_from_artifacts,
    required_history_start,
    run_multi_symbol_research,
)

DEFAULT_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]


def _load_symbols(args):
    result = {}
    if args.limit < 100:
        raise ValueError("limit must be at least 100 candles")
    cutoff = args.as_of or pd.Timestamp.now(tz="UTC")
    for symbol in args.symbols:
        key = symbol.replace("/", "")
        path = Path(args.data_dir) / f"{key}_5m.csv"
        if args.download or not path.exists():
            candles = fetch_binance_ohlcv(
                symbol=symbol, timeframe="5m", limit=args.limit, as_of=cutoff
            )
            candles = closed_5m_history(candles, cutoff)
            with atomic_output_path(path) as temp:
                candles.to_csv(temp, index=False)
        else:
            candles = closed_5m_history(load_ohlcv_csv(path), cutoff).tail(args.limit)
        result[symbol] = candles
    return result


def build_parser():
    parser = argparse.ArgumentParser(prog="crypto-quant")
    commands = parser.add_subparsers(dest="command", required=True)

    research = commands.add_parser("research", help="train and validate direction models")
    research.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    research.add_argument("--data-dir", default="data")
    research.add_argument("--download", action="store_true")
    research.add_argument("--limit", type=int, default=30000)
    research.add_argument("--as-of", help="UTC historical cutoff for downloads and cached CSVs")
    research.add_argument("--model", choices=["both", "logistic", "boosting"], default="both")
    research.add_argument("--folds", type=int, default=4)
    research.add_argument("--min-move-bps", type=float, default=0.0)
    research.add_argument("--model-dir", default="models")
    research.add_argument("--output", default="results/direction_research.json")

    predict = commands.add_parser("predict", help="continuously predict new completed five-minute candles")
    predict.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    predict.add_argument("--model-dir", default="models")
    predict.add_argument("--data-dir", default="data")
    predict.add_argument("--history-limit", type=int, default=50000)
    predict.add_argument("--poll-seconds", type=int, default=5)
    predict.add_argument("--log", default="results/predictions.csv")
    predict.add_argument("--once", action="store_true")
    return parser


def _prediction_history(symbol, model_dir, data_dir, cached, history_limit):
    first_open = required_history_start(model_dir, symbol)
    path = Path(data_dir) / f"{symbol.replace('/', '')}_prediction_history.csv"
    if cached is None and path.exists():
        cached = load_ohlcv_csv(path)
    if cached is None or cached.empty or cached["timestamp"].iloc[0] != first_open:
        if history_limit < 100:
            raise ValueError("history-limit must be at least 100 candles")
        fresh = fetch_binance_ohlcv(symbol=symbol, since=first_open.isoformat(), limit=history_limit)
        if fresh["timestamp"].iloc[0] != first_open:
            raise ValueError(f"{symbol}: history-limit does not cover the model training start")
        history = fresh
    else:
        since = cached["timestamp"].iloc[-1].isoformat()
        try:
            fresh = fetch_binance_ohlcv(symbol=symbol, since=since, limit=1000)
            history = pd.concat([cached.iloc[:-1], fresh], ignore_index=True)
        except RuntimeError:
            history = cached
    history = closed_5m_history(history)
    with atomic_output_path(path) as temp:
        history.to_csv(temp, index=False)
    return history


def _append_prediction(output, row):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        old_rows = []
        if output.exists() and output.stat().st_size:
            with output.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                old_fields = reader.fieldnames or []
                if not {"symbol", "candle_timestamp"}.issubset(old_fields):
                    raise ValueError("Prediction log is missing symbol or candle_timestamp")
                old_rows = list(reader)
            if any(
                item["symbol"] == row["symbol"] and item["candle_timestamp"] == row["candle_timestamp"]
                for item in old_rows
            ):
                return False
            fields = list(dict.fromkeys([*old_fields, *row]))
            if fields != old_fields:
                with atomic_output_path(output) as temp:
                    with temp.open("w", newline="", encoding="utf-8") as destination:
                        writer = csv.DictWriter(destination, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(old_rows)
        else:
            fields = list(row)

        with output.open("a", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            if output.stat().st_size == 0:
                writer.writeheader()
            writer.writerow({field: row.get(field, "") for field in fields})
    return True


def _score_predictions(output, symbol, candles):
    output = Path(output)
    if not output.exists() or output.stat().st_size == 0:
        return 0

    with FileLock(str(output) + ".lock"):
        data = pd.read_csv(output, dtype=str).fillna("")
        if data.empty:
            return 0
        by_time = candles.set_index("timestamp")
        changed = False
        scored = 0
        now = pd.Timestamp.now(tz="UTC").isoformat()

        for index, row in data.iterrows():
            if row["symbol"] != symbol or row.get("next_candle_color_actual") or row.get("forward_5m_return_actual"):
                continue
            source_time = pd.Timestamp(row["candle_timestamp"])
            target_time = pd.Timestamp(row["target_open_time"])
            if source_time not in by_time.index or target_time not in by_time.index:
                continue
            source = by_time.loc[source_time]
            target = by_time.loc[target_time]
            threshold = float(row.get("min_move_bps") or 0.0) / 10000.0
            color_return = float(target["close"]) / float(target["open"]) - 1.0
            forward_return = float(target["close"]) / float(source["close"]) - 1.0

            def outcome(value):
                if value > threshold:
                    return "UP"
                if value < -threshold:
                    return "DOWN"
                return "FLAT"

            color_actual = outcome(color_return)
            forward_actual = outcome(forward_return)
            data.at[index, "next_candle_color_actual"] = color_actual
            data.at[index, "next_candle_color_correct"] = (
                str(row["next_candle_color_predicted"] == color_actual).lower()
                if color_actual != "FLAT" else ""
            )
            data.at[index, "forward_5m_return_actual"] = forward_actual
            data.at[index, "forward_5m_return_correct"] = (
                str(row["forward_5m_return_predicted"] == forward_actual).lower()
                if forward_actual != "FLAT" else ""
            )
            data.at[index, "scored_at"] = now
            changed = True
            scored += 1

        if changed:
            with atomic_output_path(output) as temp:
                data.to_csv(temp, index=False)
        return scored

def _accuracy_summary(output):
    path = Path(output)
    if not path.exists() or path.stat().st_size == 0:
        return {}
    data = pd.read_csv(path)
    summary = {}
    for target in TARGETS:
        correct_column = f"{target}_correct"
        if correct_column not in data:
            continue
        scored = data[correct_column].dropna().astype(str)
        scored = scored[scored.isin(["true", "false"])]
        summary[target] = {
            "samples": int(len(scored)),
            "accuracy": float(scored.eq("true").mean()) if len(scored) else None,
        }
    return summary


def _run_predict(args):
    if args.poll_seconds < 1:
        raise ValueError("poll-seconds must be at least 1")
    last_seen = {}
    history = {}
    while True:
        for symbol in args.symbols:
            candles = _prediction_history(
                symbol, args.model_dir, args.data_dir, history.get(symbol), args.history_limit
            )
            history[symbol] = candles
            _score_predictions(args.log, symbol, candles)
            candle_time = pd.Timestamp(candles["timestamp"].iloc[-1])
            if last_seen.get(symbol) == candle_time:
                continue

            prediction = predict_latest_from_artifacts(candles, symbol, args.model_dir)
            observed_at = pd.Timestamp.now(tz="UTC")
            row = {
                "symbol": symbol,
                "observed_at": observed_at.isoformat(),
                "candle_timestamp": prediction["candle_timestamp"],
                "target_open_time": prediction["target_open_time"],
                "target_close_time": prediction["target_close_time"],
                "seconds_after_source_close": max(
                    0.0, (observed_at - pd.Timestamp(prediction["target_open_time"])).total_seconds()
                ),
                "next_candle_color_up_probability": prediction["next_candle_color"]["up_probability"],
                "next_candle_color_predicted": prediction["next_candle_color"]["predicted_direction"],
                "next_candle_color_signal": prediction["next_candle_color"]["signal"],
                "forward_5m_return_up_probability": prediction["forward_5m_return"]["up_probability"],
                "forward_5m_return_predicted": prediction["forward_5m_return"]["predicted_direction"],
                "forward_5m_return_signal": prediction["forward_5m_return"]["signal"],
                "combined_signal": prediction["combined_signal"],
                "validation_id": prediction["validation_id"],
                "min_move_bps": prediction["min_move_bps"],
                "next_candle_color_actual": "",
                "next_candle_color_correct": "",
                "forward_5m_return_actual": "",
                "forward_5m_return_correct": "",
                "scored_at": "",
            }
            if _append_prediction(args.log, row):
                print(json.dumps(row, ensure_ascii=False))
            last_seen[symbol] = candle_time

        summary = _accuracy_summary(args.log)
        if summary:
            print(json.dumps({"prediction_accuracy": summary}, ensure_ascii=False))
        if args.once:
            break
        time.sleep(args.poll_seconds)


def main():
    args = build_parser().parse_args()
    if args.command == "research":
        candles = _load_symbols(args)
        result = run_multi_symbol_research(
            candles,
            model_name=args.model,
            folds=args.folds,
            min_move_bps=args.min_move_bps,
            model_dir=args.model_dir,
        )
        output = Path(args.output)
        report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        with atomic_output_path(output) as temp:
            temp.write_text(report, encoding="utf-8")
        print(report)
        print(f"Saved research report to {output}")
    elif args.command == "predict":
        _run_predict(args)


if __name__ == "__main__":
    main()
