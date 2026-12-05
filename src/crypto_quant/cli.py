"""Command line interface for 5-minute direction research."""
import argparse
import json
from pathlib import Path

from .data import fetch_binance_ohlcv, load_ohlcv_csv
from .model import run_direction_research


def build_parser():
    parser = argparse.ArgumentParser(prog="crypto-quant")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download public spot OHLCV")
    download.add_argument("--symbol", default="BTC/USDT")
    download.add_argument("--timeframe", default="5m")
    download.add_argument("--since", default=None)
    download.add_argument("--limit", type=int, default=20000)
    download.add_argument("--output", default="data/BTCUSDT_5m.csv")

    research = commands.add_parser("research", help="train and evaluate next-candle direction models")
    research.add_argument("--csv", required=True)
    research.add_argument("--model", choices=["both", "logistic", "boosting"], default="both")
    research.add_argument("--test-size", type=float, default=0.2)
    research.add_argument("--min-move-bps", type=float, default=0.0)
    research.add_argument("--model-dir", default="models")
    research.add_argument("--output", default="results/5m_research.json")
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "download":
        candles = fetch_binance_ohlcv(args.symbol, args.timeframe, args.since, args.limit)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        candles.to_csv(output, index=False)
        print(f"Saved {len(candles)} completed candles to {output}")
        return

    candles = load_ohlcv_csv(args.csv)
    result = run_direction_research(
        candles,
        model_name=args.model,
        test_size=args.test_size,
        min_move_bps=args.min_move_bps,
        model_dir=args.model_dir,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved research report to {output}")


if __name__ == "__main__":
    main()
