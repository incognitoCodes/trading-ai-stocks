"""
alt_opportunities.py — Cross-asset opportunities beyond stocks.

Surfaces other MooMoo-tradable ideas — precious metals, broad commodities /
oil / copper, and crypto ETFs — for the daily stock-research report, so the
book isn't equities-only. For each instrument: live price, momentum/trend, and
a research-grounded "why now" read (durable driver + directional).

Read-only (yfinance). Educational context, NOT financial advice.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Grouped universe (US-listed, MooMoo-tradable). Bonds intentionally excluded.
OPP_GROUPS: list[dict] = [
    {
        "group": "Gold", "icon": "🥇",
        "instruments": [
            {"t": "GLD", "n": "SPDR Gold Shares", "kind": "Gold bullion ETF"},
            {"t": "IAU", "n": "iShares Gold Trust", "kind": "Gold bullion ETF (low-fee)"},
            {"t": "GDX", "n": "VanEck Gold Miners", "kind": "Gold miners (leveraged to gold)"},
        ],
    },
    {
        "group": "Silver", "icon": "🥈",
        "instruments": [
            {"t": "SLV", "n": "iShares Silver Trust", "kind": "Silver bullion ETF"},
            {"t": "SIL", "n": "Global X Silver Miners", "kind": "Silver miners"},
        ],
    },
    {
        "group": "Commodities & Energy", "icon": "🛢️",
        "instruments": [
            {"t": "DBC", "n": "Invesco DB Commodity", "kind": "Broad commodity basket"},
            {"t": "USO", "n": "United States Oil Fund", "kind": "WTI crude oil"},
            {"t": "CPER", "n": "US Copper Index Fund", "kind": "Copper (AI/electrification)"},
        ],
    },
    {
        "group": "Crypto", "icon": "₿",
        "instruments": [
            {"t": "IBIT", "n": "iShares Bitcoin Trust", "kind": "Spot Bitcoin ETF"},
            {"t": "ETHA", "n": "iShares Ethereum Trust", "kind": "Spot Ethereum ETF"},
        ],
    },
]

# Research-grounded driver read per instrument (durable thesis + what moves it).
# As of RESEARCH_ASOF; refresh when the macro/commodity regime shifts.
RESEARCH_ASOF = "2026-08-31"

_INSIGHT = {
    "GLD": ("Real-rate + safe-haven play. Falling real yields (Fed at 3.50–3.75% "
            "with ~55–65% odds of a Sept/Oct cut) and steady central-bank buying are "
            "structural tailwinds; a hot CPI or a hawkish Fed that lifts real yields "
            "is the main headwind."),
    "IAU": ("Same gold thesis as GLD at a lower fee — cleaner for a buy-and-hold "
            "bullion allocation; tracks the metal, not miners."),
    "GDX": ("Miners are geared ~2–3× to the gold price via margin leverage — they "
            "outperform in a gold up-move and underperform on pullbacks; watch AISC "
            "cost inflation and energy prices."),
    "SLV": ("Silver = 'gold with a semiconductor/solar kicker.' Higher beta than "
            "gold: benefits from the same rate-cut/haven bid PLUS industrial demand "
            "(solar, EVs, electronics). The gold:silver ratio is the tell — a high "
            "ratio has historically favored silver catch-up."),
    "SIL": ("Silver miners — even higher beta to the silver price than SLV; a "
            "leveraged way to play a silver breakout, with mining-cost risk."),
    "DBC": ("Broad commodity basket (energy-heavy) — an inflation hedge that moves "
            "opposite to disinflation trades. Works when growth + inflation run hot; "
            "lags in a soft-landing/disinflation tape."),
    "USO": ("WTI crude proxy. Driven by OPEC+ supply decisions, global demand, and "
            "geopolitics; note USO tracks futures and bleeds on contango — a tactical, "
            "not buy-and-hold, vehicle."),
    "CPER": ("Copper is the 'AI/electrification metal' — data-center power, grid, and "
             "EV demand vs tight mine supply. A cyclical bull tied to the same "
             "build-out driving your semis; sensitive to China growth."),
    "IBIT": ("Spot-Bitcoin ETF — a high-beta risk/liquidity play. Rate cuts, ETF "
             "inflows, and a weaker dollar are tailwinds; risk-off and yield spikes "
             "hit it hardest. Size it small — multiples more volatile than equities."),
    "ETHA": ("Spot-Ethereum ETF — higher-beta crypto than Bitcoin, with an added "
             "'on-chain activity / staking' angle; same risk-appetite drivers, more "
             "volatile."),
}


def _f(v, d=None):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return d
        return float(v)
    except (ValueError, TypeError):
        return d


class AltOpportunities:
    """Builds the cross-asset opportunities data for the report."""

    def build(self) -> list[dict]:
        groups = []
        for g in OPP_GROUPS:
            rows = []
            for inst in g["instruments"]:
                row = self._analyze(inst)
                if row:
                    rows.append(row)
            if rows:
                groups.append({"group": g["group"], "icon": g["icon"], "instruments": rows})
        return groups

    def _analyze(self, inst: dict) -> Optional[dict]:
        t = inst["t"]
        try:
            hist = yf.Ticker(t).history(period="1y", auto_adjust=True)
        except Exception as e:
            logger.debug(f"alt-opp {t} fetch failed: {e}")
            return None
        if hist is None or hist.empty:
            return None
        close = hist["Close"].dropna()
        if len(close) < 30:
            return None
        px = float(close.iloc[-1])
        prev = float(close.iloc[-2]) if len(close) >= 2 else px
        day = (px - prev) / prev * 100 if prev else 0.0

        def ret(n):
            idx = -n - 1 if len(close) > n else 0  # fall back to oldest bar
            base = float(close.iloc[idx])
            return (px - base) / base * 100 if base else None

        sma20 = float(close.tail(20).mean())
        sma50 = float(close.tail(50).mean()) if len(close) >= 50 else sma20
        if px > sma20 > sma50:
            trend = "Uptrend"
        elif px < sma20 < sma50:
            trend = "Downtrend"
        else:
            trend = "Range"
        lo52, hi52 = float(close.tail(252).min()), float(close.tail(252).max())
        pos52 = (px - lo52) / (hi52 - lo52) * 100 if hi52 > lo52 else None
        # ATR% (daily)
        hi, lo, cl = hist["High"], hist["Low"], hist["Close"]
        tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().dropna()
        atr_pct = round(float(atr.iloc[-1]) / px * 100, 1) if len(atr) else None

        return {
            "ticker": t, "name": inst["n"], "kind": inst["kind"],
            "price": round(px, 2), "day_pct": round(day, 2),
            "ret_1m": round(ret(21), 1) if ret(21) is not None else None,
            "ret_3m": round(ret(63), 1) if ret(63) is not None else None,
            "ret_1y": round(ret(252), 1) if ret(252) is not None else None,
            "trend": trend, "atr_pct": atr_pct,
            "pos52": round(pos52) if pos52 is not None else None,
            "insight": _INSIGHT.get(t, ""),
        }


if __name__ == "__main__":
    import json
    data = AltOpportunities().build()
    for g in data:
        print(f"\n{g['icon']} {g['group']}")
        for r in g["instruments"]:
            print(f"  {r['ticker']:5} ${r['price']:>9,.2f} {r['day_pct']:+.1f}%  "
                  f"1M {r['ret_1m']}% 3M {r['ret_3m']}% 1Y {r['ret_1y']}%  "
                  f"{r['trend']}  52w@{r['pos52']}%")
