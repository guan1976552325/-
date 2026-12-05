"""CLI for multi-asset five-minute research and paper trading."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .data import fetch_binance_ohlcv, load_ohlcv_csv
from .model import TARGETS, predict_latest_from_artifacts, run_multi_symbol_research

DEFAULT_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]


def _load_symbols(args):
    result = {}
    for symbol in args.symbols:
        key = symbol.replace("/", "")
        path = Path(args.data_dir) / f"{key}_5m.csv"
        if args.download or not path.exists():
            candles = fetch_binance_ohlcv(
                symbol=symbol, timeframe="5m", limit=args.limit
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            candles.to_csv(path, index=False)
        else:
            candles = load_ohlcv_csv(path)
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
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Saved research report to {output}")


def _run_paper(args):
    if args.poll_seconds < 5:
        raise ValueError("poll-seconds must be at least 5")
    from .data import fetch_binance_ohlcv

    last_seen = {}
    while True:
        now = pd.Timestamp.now(tz="UTC")
        for symbol in args.symbols:
            candles = fetch_binance_ohlcv(symbol=symbol, timeframe="5m", limit=300)
            candle_time = pd.Timestamp(candles["timestamp"].iloc[-1])
            if last_seen.get(symbol) == candle_time:
                continue
            prediction = predict_latest_from_artifacts(candles, symbol, args.model_dir)
            row = {
                "observed_at": now.isoformat(),
                "symbol": symbol,
                "candle_timestamp": candle_time.isoformat(),
                "next_candle_color_up_probability": prediction["next_candle_color"]["up_probability"],
                "forward_5m_up_probability": prediction["forward_5m_return"]["up_probability"],
                "candle_color_signal": prediction["next_candle_color"]["signal"],
                "forward_5m_signal": prediction["forward_5m_return"]["signal"],
                "consensus": prediction["consensus"],
                "mode": "PAPER_ONLY",
            }
            output = Path(args.log)
            output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([row]).to_csv(
                output, mode="a", header=not output.exists(), index=False
            )
            print(json.dumps(row, ensure_ascii=False))
            last_seen[symbol] = candle_time
        if args.once:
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
