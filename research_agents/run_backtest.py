"""
run_backtest.py — Standalone backtesting entry point.

Runs two backtests over the chosen universe:
  1. Per-ticker signal timing (v2: enter on BUY, exit on STRONG_SELL)
  2. Cross-sectional portfolio (top-K by relative strength, monthly
     rebalance) — the strategy that beat the equal-weight benchmark in
     both the in-sample and out-of-sample validation window.

Usage:
  python -m research_agents.run_backtest                     # default basket
  python -m research_agents.run_backtest --tickers AAPL MSFT NVDA SPY QQQ
  python -m research_agents.run_backtest --period 4y --top-k 4
  python -m research_agents.run_backtest --rank-by composite # comparison mode

IMPORTANT: Past performance does NOT guarantee future results.
Backtesting has inherent biases (survivorship, look-ahead, overfitting).
"""

import argparse
import logging

from research_agents.backtester import Backtester
from research_agents.data_collector import DataCollector

logging.basicConfig(level=logging.WARNING)

DEFAULT_BASKET = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN",
    "GOOGL", "META", "TSLA", "JPM", "XOM", "UNH",
]


def main():
    parser = argparse.ArgumentParser(description="Backtest signal strategies.")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_BASKET,
                        help="Tickers to backtest (default: 12-name basket)")
    parser.add_argument("--period", default="2y",
                        help="History period, e.g. 2y, 4y (default: 2y)")
    parser.add_argument("--top-k", type=int, default=4,
                        help="Portfolio size for the cross-sectional test")
    parser.add_argument("--rebalance-days", type=int, default=21,
                        help="Rebalance interval in trading days (default: 21)")
    parser.add_argument("--rank-by", choices=["strength", "composite"],
                        default="strength",
                        help="Portfolio ranking (default: strength)")
    parser.add_argument("--signals-only", action="store_true",
                        help="Skip the portfolio backtest")
    args = parser.parse_args()

    collector = DataCollector()
    print(f"Downloading {len(args.tickers)} tickers ({args.period})...")
    data = {}
    for ticker in args.tickers:
        df = collector.get_price_data(ticker, period=args.period)
        if df is not None and len(df) > 260:
            data[ticker] = df
    print(f"Got usable data for {len(data)}/{len(args.tickers)} tickers.\n")
    if not data:
        return

    backtester = Backtester()

    print("Running per-ticker signal backtest (v2)...")
    results = backtester.backtest_batch(data)
    print(backtester.format_backtest_summary(results))

    if not args.signals_only and len(data) >= args.top_k:
        print("\nRunning cross-sectional portfolio backtest...")
        portfolio = backtester.backtest_portfolio(
            data,
            top_k=args.top_k,
            rebalance_days=args.rebalance_days,
            rank_by=args.rank_by,
        )
        print(backtester.format_portfolio_summary(portfolio))


if __name__ == "__main__":
    main()
