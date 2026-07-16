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

    def backtest_batch(
        self,
        data: dict[str, pd.DataFrame],
        initial_capital: float = 100000.0,
    ) -> list[dict]:
        """Backtest multiple tickers and return sorted results."""
        results = []
        for ticker, df in data.items():
            result = self.backtest_signals(ticker, df, initial_capital)
            if result:
                results.append(result)
        return sorted(
            results, key=lambda x: x["strategy_return_pct"], reverse=True
        )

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
