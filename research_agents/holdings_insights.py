"""
holdings_insights.py — Daily bidirectional insights on the trader's holdings.

Pulls live stock/ETF positions from MooMoo and, for each, lays out how the
position could move UP or DOWN over roughly the next two weeks, driven by
upcoming events of ANY kind:
  • company events   — earnings, ex-dividend
  • sector catalysts — peer prints, policy, commodity/FX
  • US macro         — FOMC, CPI, PCE, jobs (from macro_calendar)
Leveraged ETFs get an explicit leverage + volatility-decay note.

Read-only: fetches positions and quotes; it NEVER trades. This is educational
event-scenario analysis, NOT personalized investment advice.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, date as _date_type
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from moomoo import (
        OpenSecTradeContext, OpenQuoteContext,
        TrdEnv, TrdMarket, SecurityFirm, RET_OK,
    )
    _MOOMOO_AVAILABLE = True
except Exception:  # pragma: no cover
    _MOOMOO_AVAILABLE = False

from research_agents import config as _rcfg
from research_agents import macro_calendar

logger = logging.getLogger(__name__)

# Self-contained (no options-module dependency) so this drops cleanly into the
# stocks repo. Leveraged/inverse ETFs whose daily move is amplified.
LEVERAGED_ETFS = {
    "SOXL", "SOXS", "TQQQ", "SQQQ", "SPXL", "SPXS", "TNA", "TZA",
    "KORU", "YINN", "YANG", "LABU", "LABD", "FAS", "FAZ", "UDOW", "SDOW",
    "UVXY", "SVXY", "TSLL", "NVDL", "BOIL", "KOLD", "GUSH", "DRIP",
}

_OPT_CODE_RE = re.compile(r"^(?:US\.)?[A-Z]+\d{6}[CP]\d+$")


def _is_option_code(code: str) -> bool:
    """True if a MooMoo code is an option contract (e.g. US.SOXL260831P110000)."""
    return bool(_OPT_CODE_RE.match((code or "").strip()))


# Per-ticker forward context so scenarios are specific, not generic.
# theme = what the name really tracks; movers = the catalysts that swing it.
UNDERLYING_CONTEXT: dict[str, dict] = {
    "SOXL": {
        "theme": "US semiconductors (3× daily long, ICE Semiconductor Index)",
        "leverage": 3,
        "movers": ["NVDA / AVGO / AMD / TSMC prints", "AI data-center capex",
                   "chip export-control headlines", "SOX index momentum"],
        "macro": "very high — long-duration growth, moves hard on rates/CPI/FOMC",
    },
    "KORU": {
        "theme": "South Korea equities (3× daily long, MSCI Korea)",
        "leverage": 3,
        "movers": ["Samsung Electronics & SK Hynix (memory/HBM)", "KRW/USD",
                   "global semi cycle", "Korea export data", "geopolitics (DPRK)"],
        "macro": "high — EM risk sentiment, USD strength, US rates",
    },
    "NVDA": {
        "theme": "AI / GPU semiconductors",
        "leverage": 1,
        "movers": ["quarterly earnings & guidance", "hyperscaler AI capex",
                   "China export policy", "new product cycles (Blackwell/Rubin)"],
        "macro": "high — the bellwether for AI risk appetite and rates",
    },
    "DBS": {
        "theme": "Singapore / SE-Asia banking",
        "leverage": 1,
        "movers": ["net interest margin vs SG & US rates", "MAS policy",
                   "regional loan growth", "dividend / buyback cadence",
                   "quarterly earnings"],
        "macro": "moderate — rate-sensitive; benefits from higher-for-longer, "
                 "pressured by aggressive cuts",
    },
}


# For thematic / sector ETFs the real catalysts are the CONSTITUENTS' earnings.
# w = rough index-weight tier -> event impact. "read-through" = not a holding but
# its print strongly signals the group (e.g. Micron for Korean memory names).
ETF_CONSTITUENTS: dict[str, list[dict]] = {
    "SOXL": [
        {"t": "NVDA", "n": "NVIDIA", "w": "very high"},
        {"t": "AVGO", "n": "Broadcom", "w": "very high"},
        {"t": "AMD", "n": "AMD", "w": "high"},
        {"t": "MU", "n": "Micron", "w": "high"},
        {"t": "QCOM", "n": "Qualcomm", "w": "high"},
        {"t": "TXN", "n": "Texas Instruments", "w": "high"},
        {"t": "AMAT", "n": "Applied Materials", "w": "medium"},
        {"t": "LRCX", "n": "Lam Research", "w": "medium"},
        {"t": "KLAC", "n": "KLA Corp", "w": "medium"},
        {"t": "MRVL", "n": "Marvell", "w": "medium"},
        {"t": "ADI", "n": "Analog Devices", "w": "medium"},
        {"t": "INTC", "n": "Intel", "w": "medium"},
    ],
    "KORU": [
        {"t": "005930.KS", "n": "Samsung Electronics", "w": "very high"},
        {"t": "000660.KS", "n": "SK Hynix", "w": "high"},
        {"t": "MU", "n": "Micron (memory read-through)", "w": "read-through"},
    ],
}

# Index a leveraged ETF applies its factor to (for the read-through wording).
ETF_INDEX = {
    "SOXL": ("the semis group (SOX)", 3),
    "KORU": ("Korean equities / memory names", 3),
}


def _yf_symbol(code: str) -> str:
    """MooMoo code -> yfinance ticker. US.SOXL->SOXL, SG.D05->D05.SI."""
    mkt, _, sym = code.partition(".") if "." in code else ("", "", code)
    if mkt == "SG":
        return f"{sym}.SI"
    if mkt == "HK":
        return f"{sym}.HK"
    return sym or code


def _f(v, d=0.0):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return d
        return float(v)
    except (ValueError, TypeError):
        return d


class HoldingsInsightsAdvisor:
    """Fetch stock/ETF holdings and build bidirectional event scenarios."""

    def __init__(self, host=None, port=None):
        self.host = host or getattr(_rcfg, "OPEND_HOST", "127.0.0.1")
        self.port = port or getattr(_rcfg, "OPEND_PORT", 11111)
        self._tc = None
        self._qc = None

    # ------------------------------------------------------------------ #
    def connect(self) -> bool:
        if not _MOOMOO_AVAILABLE:
            logger.warning("moomoo SDK unavailable — holdings insights disabled.")
            return False
        try:
            firm = getattr(SecurityFirm, "FUTUSG", SecurityFirm.FUTUINC)
            self._tc = OpenSecTradeContext(
                host=self.host, port=self.port,
                filter_trdmarket=TrdMarket.US, security_firm=firm,
            )
            self._qc = OpenQuoteContext(host=self.host, port=self.port)
            logger.info("Connected to MooMoo OpenD for holdings insights.")
            return True
        except Exception as e:
            logger.warning(f"Holdings insights could not connect: {e}")
            self.close()
            return False

    def close(self):
        for c in (self._tc, self._qc):
            try:
                if c is not None:
                    c.close()
            except Exception:
                pass
        self._tc = self._qc = None

    @property
    def is_connected(self) -> bool:
        return self._tc is not None and self._qc is not None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *a):
        self.close()
        return False

    # ------------------------------------------------------------------ #
    def fetch_holdings(self, trd_env=TrdEnv.REAL) -> list[dict]:
        """Open stock/ETF positions (options excluded), with a live mark."""
        if not self.is_connected:
            return []
        try:
            ret, data = self._tc.position_list_query(trd_env=trd_env)
        except Exception as e:
            logger.warning(f"position query failed: {e}")
            return []
        if ret != RET_OK or data is None or data.empty:
            return []

        rows = []
        for _, r in data.iterrows():
            code = r.get("code", "")
            if not code.startswith("US."):
                continue  # US-listed stocks/ETFs only (excludes SG/HK, e.g. DBS)
            if _is_option_code(code):
                continue  # options handled by the defensive advisor
            if _f(r.get("qty")) == 0:
                continue
            rows.append(r)

        # live marks
        codes = [r.get("code") for r in rows]
        smap = {}
        try:
            ret2, snap = self._qc.get_market_snapshot(codes)
            if ret2 == RET_OK:
                smap = {row["code"]: row for _, row in snap.iterrows()}
        except Exception:
            pass

        holdings = []
        for r in rows:
            code = r.get("code", "")
            s = smap.get(code, {})
            nominal = _f(r.get("nominal_price"))
            last = _f(s.get("last_price")) or nominal
            prev = _f(s.get("prev_close_price"))
            day_chg = ((last - prev) / prev * 100) if prev and last else None
            sym = code.split(".")[-1]
            holdings.append({
                "code": code,
                "ticker": sym,
                "yf": _yf_symbol(code),
                "name": r.get("stock_name", sym),
                "qty": _f(r.get("qty")),
                "cost_price": _f(r.get("cost_price")) or _f(r.get("average_cost")),
                "price": last,
                "day_change_pct": round(day_chg, 2) if day_chg is not None else None,
                "market_val": _f(r.get("market_val")),
                "unrealized_pl": _f(r.get("unrealized_pl")),
                "pl_ratio": _f(r.get("pl_ratio")),
                "currency": r.get("currency", "USD"),
                "is_leveraged": sym in LEVERAGED_ETFS,
            })
        return holdings

    # ------------------------------------------------------------------ #
    def enrich(self, h: dict):
        """Attach yfinance analytics + events + macro context to a holding."""
        sym = h["yf"]
        atr_pct = trend = rng52 = beta = None
        sector = industry = None
        events: list[dict] = []
        today = datetime.now().date()

        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period="6mo", auto_adjust=True)
            close = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)
            if len(close) >= 20:
                if not h.get("price") or h["price"] <= 0:
                    h["price"] = round(float(close.iloc[-1]), 2)
                # ATR% (14) from OHLC
                hi, lo, cl = hist["High"], hist["Low"], hist["Close"]
                tr = pd.concat([hi - lo, (hi - cl.shift()).abs(),
                                (lo - cl.shift()).abs()], axis=1).max(axis=1)
                atr = tr.rolling(14).mean().dropna()
                if len(atr):
                    atr_pct = round(float(atr.iloc[-1]) / float(close.iloc[-1]) * 100, 2)
                sma20 = float(close.tail(20).mean())
                sma50 = float(close.tail(50).mean()) if len(close) >= 50 else sma20
                px = float(close.iloc[-1])
                if px > sma20 > sma50:
                    trend = "Uptrend"
                elif px < sma20 < sma50:
                    trend = "Downtrend"
                else:
                    trend = "Range / mixed"
                lo52 = float(close.tail(252).min()); hi52 = float(close.tail(252).max())
                pos = (px - lo52) / (hi52 - lo52) * 100 if hi52 > lo52 else None
                rng52 = {"low": round(lo52, 2), "high": round(hi52, 2),
                         "pos_pct": round(pos, 0) if pos is not None else None}
            info = {}
            try:
                info = tk.info or {}
            except Exception:
                info = {}
            sector = info.get("sector")
            industry = info.get("industry")
            beta = info.get("beta")
            # Company events (earnings / ex-div) — mainly for single stocks
            events += self._company_events(tk, today)
        except Exception as e:
            logger.debug(f"enrich {sym} failed: {e}")

        # Look-through: for thematic/sector ETFs, the real catalysts are the
        # CONSTITUENTS' earnings (e.g. AVGO/NVDA/MU for SOXL; Samsung/SK Hynix
        # + Micron read-through for KORU).
        if h["ticker"] in ETF_CONSTITUENTS:
            events += self._constituent_events(h["ticker"], today)

        # Macro events within ~3 weeks (apply to everything, weighted by beta)
        for m in macro_calendar.upcoming_macro_events(within_days=21, today=today):
            events.append({
                "type": "macro", "name": m["event"], "date": m["date"],
                "days_away": m["days_away"], "impact": m["impact"],
                "note": m.get("note", ""),
            })

        events.sort(key=lambda e: e.get("days_away", 999))

        h["atr_pct"] = atr_pct
        h["trend"] = trend
        h["range_52w"] = rng52
        h["beta"] = round(beta, 2) if isinstance(beta, (int, float)) else None
        h["sector"] = sector
        h["industry"] = industry
        h["events"] = events
        h["ctx"] = UNDERLYING_CONTEXT.get(h["ticker"], {})
        # 2-week expected swing ≈ daily ATR × sqrt(10 trading days)
        h["exp_move_2w_pct"] = round(atr_pct * (10 ** 0.5), 1) if atr_pct else None

    @staticmethod
    def _company_events(tk, today) -> list[dict]:
        events = []
        try:
            cal = tk.calendar
        except Exception:
            cal = {}

        def _to_date(v):
            if isinstance(v, _date_type):
                return v
            if hasattr(v, "date") and callable(v.date):
                return v.date()
            if isinstance(v, str):
                try:
                    return datetime.strptime(v[:10], "%Y-%m-%d").date()
                except ValueError:
                    return None
            return None

        earn = None
        try:
            raw = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if isinstance(raw, (list, tuple, pd.Series)):
                for d in raw:
                    earn = _to_date(d)
                    if earn:
                        break
            else:
                earn = _to_date(raw)
        except Exception:
            earn = None
        if earn and today <= earn <= today + timedelta(days=45):
            days = (earn - today).days
            events.append({
                "type": "earnings", "name": "Earnings Report",
                "date": earn.strftime("%Y-%m-%d"), "days_away": days,
                "impact": "HIGH",
                "note": "Binary catalyst — the single biggest swing factor; "
                        "IV/gap risk into the print.",
            })

        exd = None
        try:
            raw = cal.get("Ex-Dividend Date") if isinstance(cal, dict) else None
            exd = _to_date(raw)
        except Exception:
            exd = None
        if exd and today <= exd <= today + timedelta(days=45):
            days = (exd - today).days
            events.append({
                "type": "exdiv", "name": "Ex-Dividend", "date": exd.strftime("%Y-%m-%d"),
                "days_away": days, "impact": "LOW",
                "note": "Price drops ~by the dividend at open on this date.",
            })
        return events

    @staticmethod
    def _constituent_events(etf_ticker: str, today, window_days: int = 45) -> list[dict]:
        """Upcoming earnings of an ETF's key constituents (the real catalysts)."""
        index_desc, lev = ETF_INDEX.get(etf_ticker, ("the group", 3))
        out = []
        for c in ETF_CONSTITUENTS.get(etf_ticker, []):
            earn = None
            try:
                cal = yf.Ticker(c["t"]).calendar
                raw = cal.get("Earnings Date") if isinstance(cal, dict) else None
                cand = raw if isinstance(raw, (list, tuple, pd.Series)) else [raw]
                for d in cand:
                    if isinstance(d, _date_type):
                        earn = d
                    elif hasattr(d, "date") and callable(d.date):
                        earn = d.date()
                    elif isinstance(d, str):
                        try:
                            earn = datetime.strptime(d[:10], "%Y-%m-%d").date()
                        except ValueError:
                            earn = None
                    if earn:
                        break
            except Exception:
                earn = None
            if not earn or not (today <= earn <= today + timedelta(days=window_days)):
                continue
            days = (earn - today).days
            w = c["w"]
            impact = "HIGH" if w in ("very high", "high") else "MEDIUM"
            if w == "read-through":
                note = (f"Not held directly, but its print is the cleanest "
                        f"read-through for {index_desc} — sets the tone for the group.")
            else:
                note = (f"{w} index weight — a beat/raise could lift {etf_ticker} "
                        f"~{lev}× the {index_desc} reaction; a miss/guide-down hits "
                        f"it just as hard.")
            out.append({
                "type": "constituent_earnings",
                "name": f"{c['n']} earnings",
                "date": earn.strftime("%Y-%m-%d"),
                "days_away": days, "impact": impact,
                "weight": w, "constituent": c["t"], "note": note,
            })
        return out

    # ------------------------------------------------------------------ #
    def scenarios(self, h: dict) -> dict:
        """Build symmetric bull / bear cases grounded in this holding's dated
        catalysts — including constituent earnings for thematic ETFs."""
        ctx = h.get("ctx", {})
        lev = ctx.get("leverage", 3 if h.get("is_leveraged") else 1)
        move = h.get("exp_move_2w_pct")
        theme = ctx.get("theme") or h.get("sector") or "the position"
        theme_short = theme.split("(")[0].strip()
        events = h.get("events", [])

        const = [e for e in events if e.get("type") == "constituent_earnings"]
        own_earn = [e for e in events if e.get("type") == "earnings"]
        macro_hi = [e for e in events if e.get("type") == "macro" and e.get("impact") == "HIGH"]
        rate_sensitive = lev >= 2 or h["ticker"] in ("SOXL", "NVDA", "KORU")

        mag = f"±{move:.0f}%" if move else "a wide range"
        bull_mag = f"+{move:.0f}%+" if move else "sharply higher"
        bear_mag = f"-{move:.0f}%+" if move else "sharply lower"

        # nearest HIGH-impact catalyst (constituent earnings now count)
        hi = [e for e in events if e.get("impact") == "HIGH"]
        near = hi[0] if hi else (events or [None])[0]
        catalyst = (f"{near['name']} — {near['date']} ({near['days_away']}d)"
                    if near else "no dated high-impact catalyst in the window")

        bull_drivers: list[str] = []
        bear_drivers: list[str] = []

        # 1) The stock's own earnings (single names)
        for e in own_earn[:1]:
            bull_drivers.append(
                f"<b>Earnings {e['date']} ({e['days_away']}d)</b>: a beat + upbeat "
                f"guide gaps it higher.")
            bear_drivers.append(
                f"<b>Earnings {e['date']} ({e['days_away']}d)</b>: a miss / soft "
                f"guide gaps it lower — binary risk.")

        # 2) Constituent earnings (ETFs) — the real, dated catalysts
        factor = f" — SOXL/KORU move ~{lev}×" if lev >= 2 else ""
        for e in const[:3]:
            nm = e["name"].replace(" earnings", "")
            wt = e.get("weight", "")
            tag = (f" [{wt} weight]" if wt not in ("", "read-through")
                   else " [memory read-through]" if wt == "read-through" else "")
            bull_drivers.append(
                f"<b>{nm} earnings {e['date']} ({e['days_away']}d)</b>: a beat/raise "
                f"lifts {theme_short}{factor}.{tag}")
            bear_drivers.append(
                f"<b>{nm} earnings {e['date']} ({e['days_away']}d)</b>: a miss/weak "
                f"guide drags {theme_short}{factor}.{tag}")

        # 3) Macro overlay (dated)
        if macro_hi:
            m = macro_hi[0]
            if rate_sensitive:
                bull_drivers.append(
                    f"<b>{m['name']} {m['date']} ({m['days_away']}d)</b>: a soft/dovish "
                    f"read → risk-on, high-beta growth leads.")
                bear_drivers.append(
                    f"<b>{m['name']} {m['date']} ({m['days_away']}d)</b>: a hot/hawkish "
                    f"read → yields up, high-beta growth sold hardest.")
            elif h["ticker"] == "DBS":
                bull_drivers.append(
                    f"<b>{m['name']} {m['date']}</b>: higher-for-longer supports NIM.")
                bear_drivers.append(
                    f"<b>{m['name']} {m['date']}</b>: dovish surprise pressures margins.")

        # 4) Thematic + trend context (fallback / colour)
        movers = ctx.get("movers", [])
        if movers and len(bull_drivers) < 4:
            bull_drivers.append("Tailwinds: " + ", ".join(movers[:2]) + ".")
        if movers and len(bear_drivers) < 4:
            bear_drivers.append("Headwinds: " + ", ".join(movers[2:4] or movers[:2]) + ".")
        trend = h.get("trend")
        if trend == "Downtrend":
            bear_drivers.append("Momentum: below its 20/50-day averages — "
                                "trend favors the downside until reclaimed.")
        elif trend == "Uptrend":
            bull_drivers.append("Momentum: above its 20/50-day averages — trend supportive.")

        if not bull_drivers:
            bull_drivers = [f"Broad strength in {theme_short}."]
        if not bear_drivers:
            bear_drivers = [f"Broad weakness in {theme_short}."]

        lev_note = ""
        if lev >= 2:
            lev_note = (
                f"This is a {lev}× daily-reset ETF: expect ~{lev}× the underlying's "
                f"daily move, and volatility decay erodes value in choppy/sideways "
                f"tape even if the index nets flat over the fortnight.")

        watch = [f"{e['date']} ({e['days_away']}d) — {e['name']}" for e in events[:5]]
        return {
            "expected_move_2w": mag,
            "bull": {"magnitude": bull_mag, "drivers": bull_drivers[:4], "catalyst": catalyst},
            "bear": {"magnitude": bear_mag, "drivers": bear_drivers[:4], "catalyst": catalyst},
            "leverage_note": lev_note.strip(),
            "watch": watch,
            "key_catalyst": catalyst,
        }

    def build(self, trd_env=TrdEnv.REAL) -> list[dict]:
        holdings = self.fetch_holdings(trd_env)
        for h in holdings:
            self.enrich(h)
            h["scenario"] = self.scenarios(h)
        # biggest positions first
        holdings.sort(key=lambda x: abs(x.get("market_val", 0)), reverse=True)
        return holdings
