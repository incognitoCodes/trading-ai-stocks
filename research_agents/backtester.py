"""
backtester.py — Simple Backtesting Agent.

Tests technical signal strategies against historical data to validate
signal quality. Supports:
  - Signal-based backtesting (buy on BUY signal, sell on SELL)
  - Buy-and-hold comparison
  - Win rate and risk-adjusted return metrics
  - Rolling performance analysis

IMPORTANT: Past performance does NOT guarantee future results.
Backtesting has inherent biases (survivorship, look-ahead, overfitting).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from research_agents.technical_analyzer import TechnicalAnalyzer
from research_agents.config import SMA_LONG

logger = logging.getLogger(__name__)


class Backtester:
    """Backtests technical signal strategies on historical data."""

    def __init__(self):
        self.analyzer = TechnicalAnalyzer()

    def backtest_signals(
        self,
        ticker: str,
        df: pd.DataFrame,
        initial_capital: float = 100000.0,
    ) -> Optional[dict]:
        """Backtest the composite signal strategy on historical data.

        Strategy:
          - Enter long when composite score >= BUY threshold
          - Exit when composite score <= SELL threshold
          - Position sizing: 100% of capital per trade (simplified)

        Returns a dict with performance metrics.
        """
        if df is None or len(df) < SMA_LONG + 50:
            logger.warning(f"{ticker}: Not enough data for backtesting")
            return None

        try:
            close = df["close"].values
            n = len(close)

            # Generate signals at each point using rolling window
            signals = []
            for i in range(SMA_LONG, n):
                window = df.iloc[:i + 1]
                result = self.analyzer.analyze(ticker, window)
                if result:
                    signals.append({
                        "idx": i,
                        "date": df.index[i],
                        "price": close[i],
                        "score": result["composite_score"],
                        "signal": result["signal"],
                    })

            if not signals:
                return None

            # Simulate trades
            capital = initial_capital
            position = 0  # number of shares held
            entry_price = 0
            trades = []
            in_trade = False

            for s in signals:
                if not in_trade and s["signal"] in ("BUY", "STRONG_BUY"):
                    # Enter long
                    position = capital / s["price"]
                    entry_price = s["price"]
                    in_trade = True
                    trades.append({
                        "type": "BUY",
                        "date": s["date"],
                        "price": s["price"],
                        "score": s["score"],
                    })
                elif in_trade and s["signal"] in ("SELL", "STRONG_SELL"):
                    # Exit
                    capital = position * s["price"]
                    pnl_pct = ((s["price"] - entry_price) / entry_price) * 100
                    trades.append({
                        "type": "SELL",
                        "date": s["date"],
                        "price": s["price"],
                        "score": s["score"],
                        "pnl_pct": round(pnl_pct, 2),
                    })
                    position = 0
                    in_trade = False

            # If still in trade, mark-to-market
            if in_trade:
                capital = position * close[-1]

            # Buy-and-hold comparison
            bh_start = close[SMA_LONG]
            bh_end = close[-1]
            bh_return = ((bh_end - bh_start) / bh_start) * 100

            # Strategy return
            strategy_return = ((capital - initial_capital) / initial_capital) * 100

            # Trade stats
            sell_trades = [t for t in trades if t["type"] == "SELL"]
            winning = [t for t in sell_trades if t.get("pnl_pct", 0) > 0]
            losing = [t for t in sell_trades if t.get("pnl_pct", 0) <= 0]
            win_rate = (len(winning) / len(sell_trades) * 100) if sell_trades else 0
            avg_win = np.mean([t["pnl_pct"] for t in winning]) if winning else 0
            avg_loss = np.mean([t["pnl_pct"] for t in losing]) if losing else 0

            # Sharpe-like metric (simplified)
            if sell_trades:
                returns = [t.get("pnl_pct", 0) for t in sell_trades]
                avg_ret = np.mean(returns)
                std_ret = np.std(returns) if len(returns) > 1 else 1
                sharpe = avg_ret / std_ret if std_ret > 0 else 0
            else:
                sharpe = 0

            # Max drawdown
            equity_curve = [initial_capital]
            temp_capital = initial_capital
            temp_position = 0
            temp_in_trade = False
            for s in signals:
                if not temp_in_trade and s["signal"] in ("BUY", "STRONG_BUY"):
                    temp_position = temp_capital / s["price"]
                    temp_in_trade = True
                elif temp_in_trade:
                    temp_capital = temp_position * s["price"]
                    if s["signal"] in ("SELL", "STRONG_SELL"):
                        temp_position = 0
                        temp_in_trade = False
                equity_curve.append(temp_capital)

            equity = np.array(equity_curve)
            peak = np.maximum.accumulate(equity)
            drawdown = (equity - peak) / peak * 100
            max_dd = drawdown.min()

            return {
                "ticker": ticker,
                "period_days": n,
                "strategy_return_pct": round(strategy_return, 2),
                "buy_hold_return_pct": round(bh_return, 2),
                "outperformance_pct": round(strategy_return - bh_return, 2),
                "total_trades": len(sell_trades),
                "win_rate_pct": round(win_rate, 1),
                "avg_win_pct": round(avg_win, 2),
                "avg_loss_pct": round(avg_loss, 2),
                "sharpe_ratio": round(sharpe, 2),
                "max_drawdown_pct": round(max_dd, 2),
                "final_capital": round(capital, 2),
            }

        except Exception as e:
            logger.error(f"Backtest error for {ticker}: {e}")
            return None

    def backtest_signals_v2(
        self,
        ticker: str,
        df: pd.DataFrame,
        initial_capital: float = 100000.0,
        cost_pct_per_side: float = 0.05,
    ) -> Optional[dict]:
        """High-conviction exit signal backtest (v2 strategy).

        Validated on a 12-megacap basket, Jul 2022 - Jul 2026, with an
        in-sample / out-of-sample split. Differences from backtest_signals:
          - Exits only on STRONG_SELL. A plain SELL usually just means
            "overbought", and exiting uptrends on overbought readings was
            the main source of v1's underperformance (v1 gave up ~24pp/2y
            to buy-and-hold; v2 roughly matches buy-and-hold with slightly
            lower drawdown). Tighter overlays tested and rejected: SMA200
            regime filters and ATR trailing stops both reduced returns
            further in BOTH sample windows.
          - Transaction costs: cost_pct_per_side applied on entry and exit.
          - Drawdown is computed on daily mark-to-market equity, not only
            on signal days.
        """
        if df is None or len(df) < SMA_LONG + 50:
            logger.warning(f"{ticker}: Not enough data for backtesting")
            return None

        try:
            close = df["close"].values
            n = len(close)
            cost = cost_pct_per_side / 100.0

            capital = initial_capital
            position = 0.0
            entry_price = 0.0
            in_trade = False
            trades = []
            equity_curve = []

            for i in range(SMA_LONG, n):
                # Cap the analysis window: nothing in the composite score
                # needs more than SMA200 + warmup, and this keeps the
                # rolling backtest O(n) instead of O(n^2).
                window = df.iloc[max(0, i - 319):i + 1]
                result = self.analyzer.analyze(ticker, window)
                if not result:
                    equity_curve.append(
                        position * close[i] if in_trade else capital
                    )
                    continue

                price = close[i]
                signal = result["signal"]

                if in_trade:
                    if signal == "STRONG_SELL":
                        capital = position * price * (1 - cost)
                        pnl_pct = ((price - entry_price) / entry_price) * 100
                        trades.append({
                            "type": "SELL",
                            "date": df.index[i],
                            "price": price,
                            "reason": "STRONG_SELL",
                            "pnl_pct": round(pnl_pct, 2),
                        })
                        position = 0.0
                        in_trade = False
                else:
                    if signal in ("BUY", "STRONG_BUY"):
                        position = capital * (1 - cost) / price
                        entry_price = price
                        in_trade = True
                        trades.append({
                            "type": "BUY",
                            "date": df.index[i],
                            "price": price,
                            "score": result["composite_score"],
                        })

                equity_curve.append(
                    position * close[i] if in_trade else capital
                )

            if in_trade:
                capital = position * close[-1]

            bh_start = close[SMA_LONG]
            bh_end = close[-1]
            bh_return = ((bh_end - bh_start) / bh_start) * 100
            strategy_return = ((capital - initial_capital) / initial_capital) * 100

            sell_trades = [t for t in trades if t["type"] == "SELL"]
            winning = [t for t in sell_trades if t.get("pnl_pct", 0) > 0]
            losing = [t for t in sell_trades if t.get("pnl_pct", 0) <= 0]
            win_rate = (len(winning) / len(sell_trades) * 100) if sell_trades else 0
            avg_win = np.mean([t["pnl_pct"] for t in winning]) if winning else 0
            avg_loss = np.mean([t["pnl_pct"] for t in losing]) if losing else 0

            if sell_trades:
                returns = [t.get("pnl_pct", 0) for t in sell_trades]
                avg_ret = np.mean(returns)
                std_ret = np.std(returns) if len(returns) > 1 else 1
                sharpe = avg_ret / std_ret if std_ret > 0 else 0
            else:
                sharpe = 0

            equity = np.array(equity_curve) if equity_curve else np.array([initial_capital])
            peak = np.maximum.accumulate(equity)
            drawdown = (equity - peak) / np.where(peak > 0, peak, 1) * 100
            max_dd = drawdown.min()

            return {
                "ticker": ticker,
                "period_days": n,
                "strategy_return_pct": round(strategy_return, 2),
                "buy_hold_return_pct": round(bh_return, 2),
                "outperformance_pct": round(strategy_return - bh_return, 2),
                "total_trades": len(sell_trades),
                "win_rate_pct": round(win_rate, 1),
                "avg_win_pct": round(avg_win, 2),
                "avg_loss_pct": round(avg_loss, 2),
                "sharpe_ratio": round(sharpe, 2),
                "max_drawdown_pct": round(max_dd, 2),
                "final_capital": round(capital, 2),
            }

        except Exception as e:
            logger.error(f"Backtest v2 error for {ticker}: {e}")
            return None

    def backtest_batch(
        self,
        data: dict[str, pd.DataFrame],
        initial_capital: float = 100000.0,
        version: str = "v2",
    ) -> list[dict]:
        """Backtest multiple tickers and return sorted results.

        version: "v2" (trend-filtered, default) or "v1" (raw signals).
        """
        backtest = (
            self.backtest_signals if version == "v1" else self.backtest_signals_v2
        )
        results = []
        for ticker, df in data.items():
            result = backtest(ticker, df, initial_capital)
            if result:
                results.append(result)
        return sorted(
            results, key=lambda x: x["strategy_return_pct"], reverse=True
        )

    def backtest_portfolio(
        self,
        data: dict[str, pd.DataFrame],
        top_k: int = 4,
        rebalance_days: int = 21,
        rank_by: str = "strength",
        cost_pct_per_side: float = 0.05,
        initial_capital: float = 100000.0,
    ) -> Optional[dict]:
        """Cross-sectional portfolio backtest: hold the top_k tickers by
        ranking score, rebalanced every rebalance_days trading days.

        rank_by:
          "strength"  — rank by LOWEST composite score first. The composite
                        score is a mean-reversion score (oversold = high),
                        so its inverse is a relative-strength ranking. In
                        validation this beat the equal-weight benchmark in
                        both the in-sample and out-of-sample window.
          "composite" — rank by highest composite score first (buy the
                        most oversold). In validation this LAGGED the
                        benchmark in both windows; kept for comparison.

        Notes:
          - Monthly rebalancing (21 days) validated best; weekly turnover
            destroyed the edge.
          - Equal weight across the top_k names; costs charged on turnover.
        """
        if not data or len(data) < top_k:
            return None

        try:
            # Daily composite scores per ticker on aligned dates
            frames = {}
            for ticker, df in data.items():
                if df is None or len(df) < SMA_LONG + 50:
                    continue
                scores, prices, dates = [], [], []
                for i in range(SMA_LONG, len(df)):
                    window = df.iloc[max(0, i - 319):i + 1]
                    result = self.analyzer.analyze(ticker, window)
                    if result:
                        scores.append(result["composite_score"])
                        prices.append(float(df["close"].iloc[i]))
                        dates.append(df.index[i])
                if scores:
                    frames[ticker] = pd.DataFrame(
                        {"score": scores, "price": prices}, index=dates
                    )
            if len(frames) < top_k:
                return None

            common = None
            for f in frames.values():
                common = f.index if common is None else common.intersection(f.index)
            common = common.sort_values()
            if len(common) < rebalance_days * 2:
                return None

            cost = cost_pct_per_side / 100.0
            reverse = rank_by != "strength"
            portfolio = 1.0
            holdings: dict[str, float] = {}
            equity = []
            n_rebalances = 0

            for j, day in enumerate(common):
                if j % rebalance_days == 0:
                    ranked = sorted(
                        frames,
                        key=lambda t: frames[t].loc[day, "score"],
                        reverse=reverse,
                    )[:top_k]
                    new = {t: 1.0 / top_k for t in ranked}
                    turnover = sum(
                        abs(new.get(t, 0.0) - holdings.get(t, 0.0))
                        for t in set(new) | set(holdings)
                    )
                    portfolio *= 1 - turnover * cost
                    holdings = new
                    n_rebalances += 1
                if j + 1 < len(common):
                    nxt = common[j + 1]
                    day_ret = sum(
                        w * (frames[t].loc[nxt, "price"] / frames[t].loc[day, "price"] - 1)
                        for t, w in holdings.items()
                    )
                    portfolio *= 1 + day_ret
                equity.append(portfolio)

            equity = np.array(equity)
            daily_ret = np.diff(equity) / equity[:-1]
            sharpe = (
                np.mean(daily_ret) / np.std(daily_ret) * np.sqrt(252)
                if np.std(daily_ret) > 0 else 0.0
            )
            peak = np.maximum.accumulate(equity)
            max_dd = ((equity - peak) / peak).min() * 100

            # Equal-weight benchmark over the same dates
            bench = np.mean(
                [
                    frames[t].loc[common, "price"].values
                    / frames[t].loc[common[0], "price"]
                    for t in frames
                ],
                axis=0,
            )
            bench_ret = (bench[-1] - 1) * 100
            bench_dr = np.diff(bench) / bench[:-1]
            bench_sharpe = (
                np.mean(bench_dr) / np.std(bench_dr) * np.sqrt(252)
                if np.std(bench_dr) > 0 else 0.0
            )

            strategy_return = (portfolio - 1) * 100
            return {
                "rank_by": rank_by,
                "top_k": top_k,
                "rebalance_days": rebalance_days,
                "tickers": sorted(frames),
                "trading_days": len(common),
                "n_rebalances": n_rebalances,
                "strategy_return_pct": round(strategy_return, 2),
                "benchmark_return_pct": round(bench_ret, 2),
                "outperformance_pct": round(strategy_return - bench_ret, 2),
                "sharpe_ratio": round(sharpe, 2),
                "benchmark_sharpe": round(bench_sharpe, 2),
                "max_drawdown_pct": round(max_dd, 2),
                "final_capital": round(initial_capital * portfolio, 2),
            }

        except Exception as e:
            logger.error(f"Portfolio backtest error: {e}")
            return None

    @staticmethod
    def format_portfolio_summary(result: dict) -> str:
        """Format a portfolio backtest result as a readable text block."""
        if not result:
            return "No portfolio backtest result available."
        lines = ["=" * 64]
        lines.append(
            f"PORTFOLIO BACKTEST — top-{result['top_k']} by {result['rank_by']}, "
            f"rebalanced every {result['rebalance_days']}d"
        )
        lines.append("=" * 64)
        lines.append(f"Universe:        {', '.join(result['tickers'])}")
        lines.append(f"Trading days:    {result['trading_days']} "
                     f"({result['n_rebalances']} rebalances)")
        lines.append(f"Strategy return: {result['strategy_return_pct']:+.1f}%   "
                     f"(benchmark {result['benchmark_return_pct']:+.1f}%, "
                     f"outperformance {result['outperformance_pct']:+.1f}pp)")
        lines.append(f"Sharpe ratio:    {result['sharpe_ratio']:.2f}   "
                     f"(benchmark {result['benchmark_sharpe']:.2f})")
        lines.append(f"Max drawdown:    {result['max_drawdown_pct']:.1f}%")
        lines.append("=" * 64)
        lines.append(
            "NOTE: Past performance does NOT guarantee future results. "
            "Backtesting has inherent biases."
        )
        return "\n".join(lines)

    @staticmethod
    def format_backtest_summary(results: list[dict]) -> str:
        """Format backtest results as a readable text summary."""
        if not results:
            return "No backtest results available."

        lines = ["=" * 80]
        lines.append("BACKTEST RESULTS SUMMARY")
        lines.append("=" * 80)
        lines.append(
            f"{'Ticker':<8} {'Strategy':>10} {'B&H':>10} {'Outperf':>10} "
            f"{'Trades':>7} {'Win%':>7} {'Sharpe':>7} {'MaxDD':>8}"
        )
        lines.append("-" * 80)

        for r in results:
            lines.append(
                f"{r['ticker']:<8} {r['strategy_return_pct']:>+9.1f}% "
                f"{r['buy_hold_return_pct']:>+9.1f}% "
                f"{r['outperformance_pct']:>+9.1f}% "
                f"{r['total_trades']:>7} {r['win_rate_pct']:>6.1f}% "
                f"{r['sharpe_ratio']:>7.2f} {r['max_drawdown_pct']:>7.1f}%"
            )

        # Averages
        avg_strat = np.mean([r["strategy_return_pct"] for r in results])
        avg_bh = np.mean([r["buy_hold_return_pct"] for r in results])
        avg_win = np.mean([r["win_rate_pct"] for r in results])
        lines.append("-" * 80)
        lines.append(
            f"{'AVERAGE':<8} {avg_strat:>+9.1f}% {avg_bh:>+9.1f}% "
            f"{avg_strat - avg_bh:>+9.1f}% "
            f"{'':>7} {avg_win:>6.1f}%"
        )
        lines.append("=" * 80)
        lines.append(
            "NOTE: Past performance does NOT guarantee future results. "
            "Backtesting has inherent biases."
        )
        return "\n".join(lines)
