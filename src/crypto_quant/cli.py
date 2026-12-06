"""Command line interface for frozen five-minute crypto direction prediction."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .data import atomic_output_path, closed_5m_history, fetch_binance_ohlcv, load_ohlcv_csv
from .features import TARGETS
from .ledger import build_forward_report, record_predictions, score_pending_predictions
from .model import (
    MODEL_NAMES,
    hash_ohlcv,
    load_prediction_bundle,
    predict_latest_from_artifacts,
    run_multi_symbol_research,
    signal_from_probability,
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

    research = commands.add_parser("research", help="train and validate frozen direction models")
    research.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    research.add_argument("--data-dir", default="data")
    research.add_argument("--download", action="store_true")
    research.add_argument("--limit", type=int, default=30000)
    research.add_argument("--as-of", help="UTC historical cutoff for downloads and cached CSVs")
    research.add_argument("--model", choices=["both", *MODEL_NAMES], default="both")
    research.add_argument("--folds", type=int, default=4)
    research.add_argument("--min-move-bps", type=float, default=0.0)
    research.add_argument("--model-dir", default="models")
    research.add_argument("--output", default="results/direction_research.json")
    research.add_argument("--walk-forward-output", default="results/walk_forward_predictions.csv")

    predict = commands.add_parser("predict", help="continuously predict newly completed five-minute candles")
    predict.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    predict.add_argument("--model-dir", default="models")
    predict.add_argument("--model-version", help="pin one immutable research/model version")
    predict.add_argument("--model", choices=["both", *MODEL_NAMES], default="both")
    predict.add_argument("--data-dir", default="data")
    predict.add_argument("--history-limit", type=int, default=50000)
    predict.add_argument("--poll-seconds", type=int, default=5)
    predict.add_argument("--db", default="results/predictions.sqlite")
    predict.add_argument("--report-output", default="results/forward_report.json")
    predict.add_argument("--report-every-hours", type=float, default=24.0)
    predict.add_argument("--once", action="store_true", help="run one polling cycle for diagnostics")

    report = commands.add_parser("report", help="build an auditable forward-prediction report")
    report.add_argument("--db", default="results/predictions.sqlite")
    report.add_argument("--output", default="results/forward_report.json")
    return parser


def _prediction_history(symbol, model_dir, data_dir, bundle, cached, history_limit):
    manifest = bundle["manifest"]
    first_open = pd.Timestamp(manifest["training_first_open"])
    model_version = manifest["model_version"]
    path = Path(data_dir) / model_version / f"{symbol.replace('/', '')}_history.csv"
    if cached is None and path.exists():
        cached = load_ohlcv_csv(path)
    if cached is None or cached.empty or cached["timestamp"].iloc[0] != first_open:
        if history_limit < 100:
            raise ValueError("history-limit must be at least 100 candles")
        fresh = fetch_binance_ohlcv(
            symbol=symbol, since=first_open.isoformat(), limit=history_limit
        )
        if fresh["timestamp"].iloc[0] != first_open:
            raise ValueError(f"{symbol}: history-limit does not cover the frozen model training start")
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


def _prediction_rows(prediction, observed_at, model_names):
    rows = []
    regime = prediction["market_regime"]
    seconds_after_close = max(
        0.0,
        (observed_at - pd.Timestamp(prediction["target_open_time"])).total_seconds(),
    )
    for target in TARGETS:
        item = prediction[target]
        probabilities = dict(item["model_probabilities"])
        probabilities["ensemble"] = item["up_probability"]
        for name, probability in probabilities.items():
            rows.append({
                "symbol": prediction["symbol"],
                "target": target,
                "model": name,
                "model_version": prediction["model_version"],
                "validation_id": prediction["validation_id"],
                "observed_at": observed_at.isoformat(),
                "candle_timestamp": prediction["candle_timestamp"],
                "target_open_time": prediction["target_open_time"],
                "target_close_time": prediction["target_close_time"],
                "seconds_after_source_close": seconds_after_close,
                "probability_up": float(probability),
                "predicted_direction": "UP" if probability >= 0.5 else "DOWN",
                "signal": signal_from_probability(float(probability)),
                "baseline_probability_up": item["baseline_probability_up"],
                "baseline_direction": item["baseline_direction"],
                "training_up_rate": item["baseline_probability_up"],
                "trend_regime": regime["trend_regime"],
                "volatility_regime": regime["volatility_regime"],
                "market_regime": regime["market_regime"],
                "min_move_bps": prediction["min_move_bps"],
                "training_data_hash": prediction["training_data_hash"],
                "prediction_data_hash": prediction["prediction_data_hash"],
                "code_version": prediction["code_version"],
            })
    return rows


def _run_predict(args):
    if args.poll_seconds < 1:
        raise ValueError("poll-seconds must be at least 1")
    if args.report_every_hours <= 0:
        raise ValueError("report-every-hours must be positive")
    selected_models = list(MODEL_NAMES) if args.model == "both" else [args.model]

    # Load the selected artifacts once. A later training run cannot silently
    # change the model used by this already-running forward-test process.
    bundles = {
        symbol: load_prediction_bundle(
            args.model_dir, symbol, args.model_version, selected_models
        )
        for symbol in args.symbols
    }
    versions = {bundle["manifest"]["model_version"] for bundle in bundles.values()}
    if len(versions) != 1:
        raise ValueError("All symbols must use the same frozen model version")

    last_seen = {}
    history = {}
    last_report = 0.0
    while True:
        for symbol in args.symbols:
            bundle = bundles[symbol]
            candles = _prediction_history(
                symbol, args.model_dir, args.data_dir, bundle,
                history.get(symbol), args.history_limit,
            )
            history[symbol] = candles
            scored = score_pending_predictions(args.db, symbol, candles)
            if scored:
                print(json.dumps({
                    "symbol": symbol,
                    "newly_scored_predictions": scored,
                }, ensure_ascii=False))

            candle_time = pd.Timestamp(candles["timestamp"].iloc[-1])
            if last_seen.get(symbol) == candle_time:
                continue
            last_seen[symbol] = candle_time

            prediction = predict_latest_from_artifacts(
                candles, symbol, model_bundle=bundle
            )
            observed_at = pd.Timestamp.now(tz="UTC")
            target_open = pd.Timestamp(prediction["target_open_time"])
            target_close = pd.Timestamp(prediction["target_close_time"])
            if not target_open <= observed_at < target_close:
                print(json.dumps({
                    "symbol": symbol,
                    "candle_timestamp": prediction["candle_timestamp"],
                    "status": "SKIPPED_LATE_FORECAST",
                    "observed_at": observed_at.isoformat(),
                    "target_close_time": prediction["target_close_time"],
                }, ensure_ascii=False))
                continue

            rows = _prediction_rows(prediction, observed_at, selected_models)
            inserted = record_predictions(args.db, rows)
            if inserted:
                print(json.dumps({
                    "symbol": symbol,
                    "model_version": prediction["model_version"],
                    "candle_timestamp": prediction["candle_timestamp"],
                    "target_open_time": prediction["target_open_time"],
                    "market_regime": prediction["market_regime"],
                    "next_candle_color": prediction["next_candle_color"],
                    "forward_5m_return": prediction["forward_5m_return"],
                    "prediction_rows_saved": inserted,
                }, ensure_ascii=False))

        now = time.time()
        if last_report == 0 or now - last_report >= args.report_every_hours * 3600:
            report = build_forward_report(args.db, args.report_output)
            print(json.dumps({
                "forward_report": args.report_output,
                "all_symbols_stable": report["all_symbols_stable"],
                "acceptance": {
                    symbol: item["status"]
                    for symbol, item in report["acceptance_by_symbol"].items()
                },
            }, ensure_ascii=False))
            last_report = now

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
            walk_forward_output=args.walk_forward_output,
        )
        output = Path(args.output)
        report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        with atomic_output_path(output) as temp:
            temp.write_text(report, encoding="utf-8")
        print(report)
        print(f"Saved research report to {output}")
    elif args.command == "predict":
        _run_predict(args)
    elif args.command == "report":
        report = build_forward_report(args.db, args.output)
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        print(f"Saved forward report to {args.output}")


if __name__ == "__main__":
    main()
