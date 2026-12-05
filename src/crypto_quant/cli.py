"""CLI for multi-asset five-minute research and paper trading."""
import argparse
import csv
import json
import time
from pathlib import Path

import pandas as pd
from filelock import FileLock

from .data import FIVE_MINUTES, atomic_output_path, closed_5m_history, fetch_binance_ohlcv, load_ohlcv_csv
from .model import load_paper_manifest, predict_latest_from_artifacts, run_multi_symbol_research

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

    research = commands.add_parser("research", help="multi-asset walk-forward research")
    research.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    research.add_argument("--data-dir", default="data")
    research.add_argument("--download", action="store_true")
    research.add_argument("--limit", type=int, default=20000)
    research.add_argument("--as-of", help="UTC historical cutoff for downloads and cached CSVs")
    research.add_argument("--model", choices=["both", "logistic", "boosting"], default="both")
    research.add_argument("--folds", type=int, default=4)
    research.add_argument("--min-move-bps", type=float, default=0.0)
    research.add_argument("--fee-bps", type=float, default=10.0)
    research.add_argument("--slippage-bps", type=float, default=5.0)
    research.add_argument("--capital", type=float, default=10000.0)
    research.add_argument("--model-dir", default="models")
    research.add_argument("--output", default="results/multi_5m_research.json")

    paper = commands.add_parser("paper", help="poll completed candles and log paper signals")
    paper.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    paper.add_argument("--model-dir", default="models")
    paper.add_argument("--poll-seconds", type=int, default=15)
    paper.add_argument("--log", default="results/paper_signals.csv")
    paper.add_argument("--once", action="store_true")
    return parser


def _run_research(args):
    candles = _load_symbols(args)
    result = run_multi_symbol_research(
        candles,
        model_name=args.model,
        folds=args.folds,
        min_move_bps=args.min_move_bps,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        initial_capital=args.capital,
        model_dir=args.model_dir,
    )
    output = Path(args.output)
    report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with atomic_output_path(output) as temp:
        temp.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved research report to {output}")


def _append_signal(output, row):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        has_rows = output.exists() and output.stat().st_size > 0
        fields = list(row)
        if has_rows:
            with output.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                old_fields = reader.fieldnames or []
                if not {"symbol", "candle_timestamp"}.issubset(old_fields):
                    raise ValueError("Paper log is missing symbol or candle_timestamp")
                if any(r["symbol"] == row["symbol"] and r["candle_timestamp"] == row["candle_timestamp"]
                       for r in reader):
                    return False
            fields = list(dict.fromkeys([*old_fields, *row]))
            if fields != old_fields:
                # Upgrade an existing log without assigning validation to past forecasts.
                with atomic_output_path(output) as temp_path:
                    with output.open(newline="", encoding="utf-8") as src, temp_path.open("w", newline="", encoding="utf-8") as dest:
                        writer = csv.DictWriter(dest, fieldnames=fields)
                        writer.writeheader()
                        for old in csv.DictReader(src):
                            old.setdefault("validation_status", "UNVERIFIED")
                            old.setdefault("paper_action", "NO_TRADE")
                            writer.writerow(old)
        with output.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not has_rows:
                writer.writeheader()
            writer.writerow(row)
        return True


def _paper_history(symbol, model_dir, cached):
    manifest = load_paper_manifest(model_dir, symbol)
    if not manifest:
        return fetch_binance_ohlcv(symbol=symbol, limit=300)
    first = pd.Timestamp(manifest["first_open"])
    if cached is None or cached["timestamp"].iloc[0] != first:
        cached = None
        since = first
    else:
        since = cached["timestamp"].iloc[-1]
    limit = max(100, (pd.Timestamp.now(tz="UTC") - since) // FIVE_MINUTES + 2)
    fresh = fetch_binance_ohlcv(symbol=symbol, since=since.isoformat(), limit=limit)
    if cached is None:
        return fresh
    return pd.concat([cached.iloc[:-1], fresh], ignore_index=True)


def _run_paper(args):
    if args.poll_seconds < 5:
        raise ValueError("poll-seconds must be at least 5")
    last_seen = {}
    history = {}
    while True:
        expired = []
        for symbol in args.symbols:
            candles = _paper_history(symbol, args.model_dir, history.get(symbol))
            history[symbol] = candles
            candle_time = pd.Timestamp(candles["timestamp"].iloc[-1])
            if last_seen.get(symbol) == candle_time:
                continue
            prediction = predict_latest_from_artifacts(candles, symbol, args.model_dir)
            now = pd.Timestamp.now(tz="UTC")
            target_open = pd.Timestamp(prediction["target_open_time"])
            if not target_open <= now < pd.Timestamp(prediction["target_close_time"]):
                print(f"{symbol}: forecast window is not current at {now.isoformat()}, skipping")
                expired.append(symbol)
                continue
            row = {
                "observed_at": now.isoformat(),
                "symbol": symbol,
                "candle_timestamp": prediction["candle_timestamp"],
                "next_candle_color_up_probability": prediction["next_candle_color"]["up_probability"],
                "forward_5m_up_probability": prediction["forward_5m_return"]["up_probability"],
                "candle_color_signal": prediction["next_candle_color"]["signal"],
                "forward_5m_signal": prediction["forward_5m_return"]["signal"],
                "consensus": prediction["consensus"],
                "mode": "PAPER_ONLY",
                "target_open_time": prediction["target_open_time"],
                "target_close_time": prediction["target_close_time"],
                "seconds_into_target": (now - target_open).total_seconds(),
                "validation_status": prediction["validation_status"],
                "validation_id": prediction["validation_id"],
                "min_move_bps": prediction["min_move_bps"],
                "paper_action": prediction["paper_action"],
            }
            if _append_signal(args.log, row):
                print(json.dumps(row, ensure_ascii=False))
            last_seen[symbol] = pd.Timestamp(prediction["candle_timestamp"])
        if args.once:
            if expired:
                raise RuntimeError(f"No current forecast for {', '.join(expired)}")
            break
        time.sleep(args.poll_seconds)


def main():
    args = build_parser().parse_args()
    if args.command == "research":
        _run_research(args)
    elif args.command == "paper":
        _run_paper(args)


if __name__ == "__main__":
    main()
