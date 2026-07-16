"""
deep_researcher.py — JP Morgan Institutional-Grade Deep Research Module.

Takes a focused list of buy candidates (typically 15-25 stocks identified by
the upstream pipeline) and performs rigorous due diligence before recommending
a position. This is the institutional layer that a senior analyst would run
before putting capital to work.

Research dimensions:
  A) Multi-Year Financial Trends       — Revenue, OpIncome, NI, FCF trajectories
  B) Balance Sheet Fortress Score      — Net cash, leverage, coverage ratios (0-100)
  C) Cash Flow Quality                 — FCF yield, margin, cash conversion
  D) Earnings Quality Signals          — Next earnings, analyst coverage & revisions
  E) Insider & Institutional Activity  — Holder concentration, insider transactions
  F) Fair Value Estimate               — DCF-lite (FCF × growth multiple)
  G) Investment Thesis                 — Auto-generated institutional narrative
  H) Risk Assessment                   — Specific, data-driven risk factors
  I) Entry / Target / Stop Framework   — Actionable trade parameters

DISCLAIMER: Research signals only — not investment advice.
"""

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_RATE_LIMIT_SECONDS = 0.5          # Delay between ticker fetches
_LARGE_CAP_THRESHOLD = 10_000_000_000   # $10B market cap
_MID_CAP_STOP_PCT   = -0.12        # -12% stop for mid-cap
_LARGE_CAP_STOP_PCT = -0.08        # -8%  stop for large-cap

# FCF multiple bands keyed by (min_growth, max_growth) → (low_mult, high_mult)
_FCF_MULT_BANDS = [
    (0.30, float("inf"), 35, 40),
    (0.15, 0.30,        25, 35),
    (0.05, 0.15,        18, 25),
    (0.00, 0.05,        15, 18),
    (float("-inf"), 0,  10, 15),
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _safe_get(df: pd.DataFrame, keys: list[str], col_idx: int = 0):
    """
    Try multiple row-key names against a DataFrame and return the scalar value
    at *col_idx* (column index, 0 = most-recent).  Returns None on any failure.
    """
    if df is None or df.empty:
        return None
    for key in keys:
        if key in df.index:
            try:
                row = df.loc[key]
                if isinstance(row, pd.Series) and len(row) > col_idx:
                    val = row.iloc[col_idx]
                    if pd.notna(val):
                        return float(val)
            except Exception:
                continue
    return None


def _safe_series(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """
    Return the full row (all columns) as a pd.Series for the first matching key.
    Useful for multi-year trend extraction.  Returns empty Series on failure.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for key in keys:
        if key in df.index:
            try:
                row = df.loc[key].dropna()
                return pd.to_numeric(row, errors="coerce").dropna()
            except Exception:
                continue
    return pd.Series(dtype=float)


def _pct_change(new_val, old_val) -> Optional[float]:
    """Return percentage change; None if inputs are invalid."""
    if old_val is None or new_val is None:
        return None
    try:
        old_val = float(old_val)
        new_val = float(new_val)
        if old_val == 0:
            return None
        return (new_val - old_val) / abs(old_val)
    except (TypeError, ValueError):
        return None


def _cagr(start_val, end_val, periods: int) -> Optional[float]:
    """Compound annual growth rate over *periods* years."""
    if start_val is None or end_val is None or periods <= 0:
        return None
    try:
        s, e = float(start_val), float(end_val)
        if s <= 0 or e <= 0:
            return None
        return (e / s) ** (1.0 / periods) - 1.0
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _classify_trend(series: pd.Series) -> str:
    """
    Classify a time-ordered (oldest → newest) numeric series as:
    'accelerating', 'growing', 'decelerating', 'declining', or 'flat'.
    """
    vals = series.dropna().values
    if len(vals) < 2:
        return "insufficient data"
    # yfinance returns newest column first, so reverse for chronological order
    vals = vals[::-1]
    changes = np.diff(vals) / np.abs(vals[:-1] + 1e-9)
    avg_change = float(np.mean(changes))
    if avg_change > 0.25:
        return "accelerating"
    elif avg_change > 0.03:
        return "growing"
    elif avg_change > -0.03:
        return "flat"
    elif avg_change > -0.15:
        return "decelerating"
    else:
        return "declining"


def _fmt_b(val) -> str:
    """Format a large dollar value into $XB / $XM strings."""
    if val is None:
        return "N/A"
    try:
        v = float(val)
        if abs(v) >= 1e9:
            return f"${v / 1e9:.1f}B"
        elif abs(v) >= 1e6:
            return f"${v / 1e6:.0f}M"
        else:
            return f"${v:,.0f}"
    except (TypeError, ValueError):
        return "N/A"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class DeepResearcher:
    """
    Institutional-grade deep-due-diligence engine.

    Usage::

        researcher = DeepResearcher()
        result  = researcher.research_stock("MSFT")
        results = researcher.research_batch(["MSFT", "AAPL", "NVDA"])
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def research_stock(self, ticker: str) -> dict:
        """
        Perform comprehensive deep research on a single ticker.

        Parameters
        ----------
        ticker : str
            Stock symbol (e.g. "MSFT").

        Returns
        -------
        dict
            Full research packet with keys:
            ticker, price, market_cap, financial_trends,
            balance_sheet_score, cashflow_quality, earnings_signals,
            institutional_activity, fair_value, investment_thesis,
            risks, trade_framework, research_quality_score.
        """
        logger.info("DeepResearcher: starting research on %s", ticker)

        stock   = yf.Ticker(ticker)
        info    = self._safe_info(stock)
        price   = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0
        mkt_cap = info.get("marketCap") or 0.0

        # ---- Pull raw financial statements once -------------------------
        fins   = self._safe_financials(stock, "financials")
        cf     = self._safe_financials(stock, "cashflow")
        bs     = self._safe_financials(stock, "balance_sheet")

        # ---- Run each research section ----------------------------------
        fin_trends  = self._financial_trends(fins, cf, mkt_cap)
        bs_score    = self._balance_sheet_score(bs, fins, info, mkt_cap)
        cf_quality  = self._cashflow_quality(cf, fins, mkt_cap)
        earn_sig    = self._earnings_signals(stock, info)
        inst_act    = self._institutional_activity(stock)
        fair_val    = self._fair_value(cf, fins, info, mkt_cap, fin_trends)
        risks       = self._risk_assessment(info, fin_trends, bs_score, cf_quality, inst_act, fair_val)
        trade_fw    = self._trade_framework(price, mkt_cap, fair_val, info)
        thesis      = self._investment_thesis(ticker, price, info, fin_trends, cf_quality, bs_score, fair_val, earn_sig)
        quality_sc  = self._research_quality_score(fins, cf, bs, info)

        result = {
            "ticker":                  ticker,
            "price":                   round(price, 2),
            "market_cap":              mkt_cap,
            "market_cap_fmt":          _fmt_b(mkt_cap),
            "financial_trends":        fin_trends,
            "balance_sheet_score":     bs_score,
            "cashflow_quality":        cf_quality,
            "earnings_signals":        earn_sig,
            "institutional_activity":  inst_act,
            "fair_value":              fair_val,
            "investment_thesis":       thesis,
            "risks":                   risks,
            "trade_framework":         trade_fw,
            "research_quality_score":  quality_sc,  # 0-100, higher = more data available
        }

        logger.info(
            "DeepResearcher: %s complete — FV $%.0f | BS Score %s | CF quality: %s",
            ticker,
            fair_val.get("fair_value_mid") or 0,
            bs_score.get("score", "N/A"),
            cf_quality.get("quality_label", "N/A"),
        )
        return result

    def research_batch(self, tickers: list[str]) -> dict[str, dict]:
        """
        Research a batch of tickers with rate-limiting and per-ticker error isolation.

        Parameters
        ----------
        tickers : list[str]
            List of stock symbols.

        Returns
        -------
        dict[str, dict]
            Mapping of ticker → research result.  Tickers that fail are included
            with an "error" key explaining what went wrong.
        """
        results: dict[str, dict] = {}
        total = len(tickers)

        for idx, ticker in enumerate(tickers, start=1):
            logger.info("DeepResearcher batch: %d/%d — %s", idx, total, ticker)
            try:
                results[ticker] = self.research_stock(ticker)
            except Exception as exc:
                logger.warning("DeepResearcher: %s failed — %s", ticker, exc)
                results[ticker] = {
                    "ticker": ticker,
                    "error":  str(exc),
                }
            finally:
                if idx < total:
                    time.sleep(_RATE_LIMIT_SECONDS)

        logger.info("DeepResearcher batch complete: %d/%d succeeded", sum(1 for v in results.values() if "error" not in v), total)
        return results

    # ------------------------------------------------------------------
    # Section A — Multi-Year Financial Trends
    # ------------------------------------------------------------------

    def _financial_trends(self, fins: pd.DataFrame, cf: pd.DataFrame, mkt_cap: float) -> dict:
        """Compute 3-year revenue/income/FCF trajectories and CAGR."""

        rev_series = _safe_series(fins, ["Total Revenue"])
        op_series  = _safe_series(fins, ["Operating Income", "Ebit"])
        ni_series  = _safe_series(fins, ["Net Income"])
        ocf_series = _safe_series(cf,   ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex_s    = _safe_series(cf,   ["Capital Expenditures", "Capital Expenditure"])

        # Build FCF series
        if not ocf_series.empty and not capex_s.empty:
            # Align on shared date columns; capex is usually negative in yfinance
            shared_idx = ocf_series.index.intersection(capex_s.index)
            fcf_series = ocf_series[shared_idx] + capex_s[shared_idx]  # capex already negative
            # If capex appears positive (some yfinance versions), flip sign
            if not capex_s.empty and capex_s.iloc[0] > 0:
                fcf_series = ocf_series[shared_idx] - capex_s[shared_idx]
        else:
            fcf_series = pd.Series(dtype=float)

        # Latest / oldest available values (series ordered newest→oldest by yfinance)
        def _latest(s):  return float(s.iloc[0])  if len(s) >= 1 else None
        def _oldest3(s): return float(s.iloc[min(3, len(s)-1)]) if len(s) >= 2 else None

        rev_latest  = _latest(rev_series)
        rev_oldest  = _oldest3(rev_series)
        rev_cagr    = _cagr(rev_oldest, rev_latest, min(3, len(rev_series)-1)) if rev_oldest else None

        # YoY growth for most recent period
        rev_yoy = _pct_change(
            _latest(rev_series),
            float(rev_series.iloc[1]) if len(rev_series) >= 2 else None
        )

        # Margin expansion
        gp_series  = _safe_series(fins, ["Gross Profit"])
        latest_gross_margin = None
        avg3_gross_margin   = None
        if not gp_series.empty and not rev_series.empty:
            gm_series = gp_series / (rev_series + 1e-9)
            latest_gross_margin = float(gm_series.iloc[0]) if len(gm_series) >= 1 else None
            avg3_gross_margin   = float(gm_series.iloc[:3].mean()) if len(gm_series) >= 1 else None

        latest_op_margin = None
        avg3_op_margin   = None
        if not op_series.empty and not rev_series.empty:
            shared = op_series.index.intersection(rev_series.index)
            if len(shared):
                om_series = op_series[shared] / (rev_series[shared] + 1e-9)
                latest_op_margin = float(om_series.iloc[0]) if len(om_series) >= 1 else None
                avg3_op_margin   = float(om_series.iloc[:3].mean()) if len(om_series) >= 1 else None

        margin_expansion = None
        if latest_op_margin is not None and avg3_op_margin is not None:
            margin_expansion = latest_op_margin - avg3_op_margin

        return {
            # Trends
            "revenue_trend":        _classify_trend(rev_series),
            "op_income_trend":      _classify_trend(op_series),
            "net_income_trend":     _classify_trend(ni_series),
            "fcf_trend":            _classify_trend(fcf_series),
            # Latest values
            "revenue_latest":       round(rev_latest / 1e9, 2) if rev_latest else None,   # $B
            "revenue_latest_fmt":   _fmt_b(rev_latest),
            "op_income_latest":     round(float(op_series.iloc[0]) / 1e9, 2) if len(op_series) >= 1 else None,
            "net_income_latest":    round(float(ni_series.iloc[0]) / 1e9, 2) if len(ni_series) >= 1 else None,
            "fcf_latest":           round(float(fcf_series.iloc[0]) / 1e9, 2) if len(fcf_series) >= 1 else None,
            "fcf_latest_fmt":       _fmt_b(float(fcf_series.iloc[0])) if len(fcf_series) >= 1 else "N/A",
            # Growth rates
            "revenue_cagr_3y":      round(rev_cagr * 100, 1) if rev_cagr is not None else None,
            "revenue_yoy":          round(rev_yoy * 100, 1)  if rev_yoy  is not None else None,
            # Margins
            "gross_margin_latest":  round(latest_gross_margin * 100, 1) if latest_gross_margin is not None else None,
            "gross_margin_3y_avg":  round(avg3_gross_margin   * 100, 1) if avg3_gross_margin   is not None else None,
            "op_margin_latest":     round(latest_op_margin    * 100, 1) if latest_op_margin    is not None else None,
            "op_margin_3y_avg":     round(avg3_op_margin      * 100, 1) if avg3_op_margin      is not None else None,
            "margin_expansion_pp":  round(margin_expansion    * 100, 1) if margin_expansion    is not None else None,
            "margin_direction":     ("expanding" if margin_expansion and margin_expansion > 0.005
                                     else "compressing" if margin_expansion and margin_expansion < -0.005
                                     else "stable"),
        }

    # ------------------------------------------------------------------
    # Section B — Balance Sheet Fortress Score
    # ------------------------------------------------------------------

    def _balance_sheet_score(self, bs: pd.DataFrame, fins: pd.DataFrame, info: dict, mkt_cap: float) -> dict:
        """Compute a 0-100 balance sheet quality score."""

        total_cash  = _safe_get(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Total Cash"])
        total_debt  = _safe_get(bs, ["Total Debt", "Long Term Debt"])
        total_eq    = _safe_get(bs, ["Total Stockholder Equity", "Stockholders Equity", "Total Stockholders Equity",
                                      "Common Stock Equity"])
        total_assets = _safe_get(bs, ["Total Assets"])

        op_income  = _safe_get(fins, ["Operating Income", "Ebit"])
        int_exp    = _safe_get(fins, ["Interest Expense", "Interest And Debt Expense"])

        net_cash   = (total_cash - total_debt) if (total_cash is not None and total_debt is not None) else None
        cur_ratio  = info.get("currentRatio")
        de_ratio   = info.get("debtToEquity")

        # Interest coverage ratio: OpIncome / |InterestExpense|
        int_coverage = None
        if op_income is not None and int_exp is not None and int_exp != 0:
            int_coverage = round(op_income / abs(int_exp), 1)

        # Cash as % of market cap
        cash_pct_mktcap = None
        if total_cash and mkt_cap > 0:
            cash_pct_mktcap = round(total_cash / mkt_cap * 100, 1)

        # ----- Scoring --------------------------------------------------
        score = 50  # baseline

        # Net cash / debt position (±20 pts)
        if net_cash is not None:
            if net_cash > 0:
                score += min(20, int(net_cash / max(mkt_cap, 1) * 200))
            else:
                debt_ratio = abs(net_cash) / max(mkt_cap, 1)
                score -= min(20, int(debt_ratio * 100))

        # Interest coverage (±15 pts)
        if int_coverage is not None:
            if int_coverage > 15:
                score += 15
            elif int_coverage > 8:
                score += 10
            elif int_coverage > 4:
                score += 5
            elif int_coverage > 2:
                score -= 5
            else:
                score -= 15
        else:
            # No interest expense likely means no debt — good sign
            if total_debt is None or (total_debt is not None and total_debt < 1e6):
                score += 10

        # Current ratio (±10 pts)
        if cur_ratio is not None:
            if cur_ratio > 2.5:
                score += 10
            elif cur_ratio > 1.5:
                score += 7
            elif cur_ratio > 1.0:
                score += 3
            elif cur_ratio < 0.8:
                score -= 10

        # D/E ratio (±5 pts)
        if de_ratio is not None:
            if de_ratio < 30:       # yfinance returns as percentage
                score += 5
            elif de_ratio < 100:
                score += 2
            elif de_ratio > 200:
                score -= 5

        score = max(0, min(100, score))

        # Label
        if score >= 80:
            label = "Fortress"
        elif score >= 60:
            label = "Strong"
        elif score >= 40:
            label = "Adequate"
        elif score >= 20:
            label = "Weak"
        else:
            label = "Distressed"

        return {
            "score":              score,
            "label":              label,
            "net_cash_fmt":       _fmt_b(net_cash),
            "net_cash":           round(net_cash / 1e9, 2) if net_cash is not None else None,
            "total_cash":         round(total_cash / 1e9, 2) if total_cash is not None else None,
            "total_debt":         round(total_debt / 1e9, 2) if total_debt is not None else None,
            "interest_coverage":  int_coverage,
            "current_ratio":      round(cur_ratio, 2) if cur_ratio else None,
            "debt_to_equity":     round(de_ratio, 1)  if de_ratio  else None,
            "cash_pct_mktcap":    cash_pct_mktcap,
        }

    # ------------------------------------------------------------------
    # Section C — Cash Flow Quality
    # ------------------------------------------------------------------

    def _cashflow_quality(self, cf: pd.DataFrame, fins: pd.DataFrame, mkt_cap: float) -> dict:
        """Compute FCF yield, FCF margin, cash conversion ratio, etc."""

        ocf_series = _safe_series(cf,   ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex_s    = _safe_series(cf,   ["Capital Expenditures", "Capital Expenditure"])
        rev_series = _safe_series(fins, ["Total Revenue"])
        ni_series  = _safe_series(fins, ["Net Income"])

        # Latest values
        ocf_latest   = float(ocf_series.iloc[0]) if len(ocf_series) >= 1 else None
        capex_latest = float(capex_s.iloc[0])    if len(capex_s)    >= 1 else None
        rev_latest   = float(rev_series.iloc[0]) if len(rev_series) >= 1 else None
        ni_latest    = float(ni_series.iloc[0])  if len(ni_series)  >= 1 else None

        # Normalise capex sign: should be negative (outflow)
        if capex_latest is not None and capex_latest > 0:
            capex_latest = -capex_latest

        fcf_latest = None
        if ocf_latest is not None and capex_latest is not None:
            fcf_latest = ocf_latest + capex_latest   # capex already negative

        # Key metrics
        fcf_yield        = round(fcf_latest / mkt_cap * 100, 2) if (fcf_latest is not None and mkt_cap > 0) else None
        fcf_margin       = round(fcf_latest / rev_latest * 100, 1) if (fcf_latest and rev_latest) else None
        capex_intensity  = round(abs(capex_latest) / rev_latest * 100, 1) if (capex_latest and rev_latest) else None
        cash_conversion  = round(fcf_latest / ni_latest * 100, 1) if (fcf_latest and ni_latest and ni_latest > 0) else None

        # OCF growth trend
        ocf_growth_trend = _classify_trend(ocf_series)

        # Quality label
        quality_label = "Unknown"
        if fcf_yield is not None:
            if fcf_yield > 5 and (cash_conversion is None or cash_conversion > 80):
                quality_label = "High"
            elif fcf_yield > 2:
                quality_label = "Solid"
            elif fcf_yield > 0:
                quality_label = "Modest"
            else:
                quality_label = "Negative FCF"

        return {
            "fcf_latest":           round(fcf_latest / 1e9, 2) if fcf_latest is not None else None,
            "fcf_latest_fmt":       _fmt_b(fcf_latest),
            "ocf_latest_fmt":       _fmt_b(ocf_latest),
            "capex_latest_fmt":     _fmt_b(capex_latest),
            "fcf_yield":            fcf_yield,            # %
            "fcf_margin":           fcf_margin,           # %
            "cash_conversion":      cash_conversion,      # FCF/NI %
            "capex_intensity":      capex_intensity,      # %
            "ocf_growth_trend":     ocf_growth_trend,
            "quality_label":        quality_label,
        }

    # ------------------------------------------------------------------
    # Section D — Earnings Quality Signals
    # ------------------------------------------------------------------

    def _earnings_signals(self, stock: yf.Ticker, info: dict) -> dict:
        """Fetch next earnings date, analyst coverage, and estimate revisions."""

        # Next earnings date
        next_earnings = None
        try:
            earnings_dates = stock.earnings_dates
            if earnings_dates is not None and not earnings_dates.empty:
                today = pd.Timestamp.now(tz="UTC")
                future = earnings_dates[earnings_dates.index > today]
                if not future.empty:
                    next_earnings = str(future.index[0].date())
        except Exception as exc:
            logger.debug("earnings_dates unavailable for %s: %s", info.get("symbol", "?"), exc)

        # Analyst coverage & target
        n_analysts         = info.get("numberOfAnalystOpinions") or info.get("numberOfAnalysts")
        target_mean        = info.get("targetMeanPrice")
        target_high        = info.get("targetHighPrice")
        target_low         = info.get("targetLowPrice")
        recommendation     = info.get("recommendationKey", "N/A")
        price              = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0

        upside_to_target = None
        if target_mean and price:
            upside_to_target = round((target_mean - price) / price * 100, 1)

        # EPS surprise history (earnings_history if available)
        avg_eps_surprise = None
        try:
            eh = stock.earnings_history
            if eh is not None and not eh.empty and "surprisePercent" in eh.columns:
                avg_eps_surprise = round(float(eh["surprisePercent"].tail(4).mean()) * 100, 1)
        except Exception:
            pass

        return {
            "next_earnings_date":     next_earnings,
            "n_analysts":             n_analysts,
            "target_mean":            round(target_mean, 2) if target_mean else None,
            "target_high":            round(target_high, 2) if target_high else None,
            "target_low":             round(target_low, 2)  if target_low  else None,
            "recommendation":         recommendation,
            "upside_to_consensus":    upside_to_target,  # %
            "avg_eps_surprise_4q":    avg_eps_surprise,  # % — positive = beats
            "analyst_interest":       ("High" if n_analysts and n_analysts >= 20
                                       else "Moderate" if n_analysts and n_analysts >= 10
                                       else "Low" if n_analysts
                                       else "Unknown"),
        }

    # ------------------------------------------------------------------
    # Section E — Insider & Institutional Activity
    # ------------------------------------------------------------------

    def _institutional_activity(self, stock: yf.Ticker) -> dict:
        """Summarise top institutional holders and recent insider transactions."""

        # Institutional holders
        top_holder     = None
        n_inst_holders = None
        inst_pct_held  = None
        try:
            ih = stock.institutional_holders
            if ih is not None and not ih.empty:
                n_inst_holders = len(ih)
                if "pctHeld" in ih.columns:
                    inst_pct_held = round(float(ih["pctHeld"].sum()) * 100, 1)
                elif "% Out" in ih.columns:
                    inst_pct_held = round(float(ih["% Out"].sum()) * 100, 1)
                holder_col = "Holder" if "Holder" in ih.columns else ih.columns[0]
                top_holder = str(ih.iloc[0][holder_col]) if len(ih) > 0 else None
        except Exception as exc:
            logger.debug("institutional_holders error: %s", exc)

        # Insider transactions
        insider_bias       = "neutral"
        insider_net_value  = None
        insider_summary    = []
        try:
            it = stock.insider_transactions
            if it is not None and not it.empty:
                # Recent 90-day transactions
                date_col = None
                for c in ["Start Date", "startDate", "Date", "date", "Transaction Date"]:
                    if c in it.columns:
                        date_col = c
                        break

                recent = it
                if date_col:
                    try:
                        it[date_col] = pd.to_datetime(it[date_col], errors="coerce", utc=True)
                        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=90)
                        recent = it[it[date_col] >= cutoff]
                    except Exception:
                        recent = it

                # Tally buys vs sells
                shares_col = None
                for c in ["Shares", "shares", "Value", "value"]:
                    if c in recent.columns:
                        shares_col = c
                        break

                type_col = None
                for c in ["Text", "text", "Transaction", "transaction", "Type", "type"]:
                    if c in recent.columns:
                        type_col = c
                        break

                buy_val  = 0.0
                sell_val = 0.0
                if type_col and shares_col:
                    for _, row in recent.iterrows():
                        txt = str(row.get(type_col, "")).lower()
                        val = abs(float(row.get(shares_col, 0) or 0))
                        if "sale" in txt or "sell" in txt or "sold" in txt:
                            sell_val += val
                        elif "purchase" in txt or "buy" in txt or "bought" in txt or "acquisition" in txt:
                            buy_val  += val

                insider_net_value = buy_val - sell_val
                if buy_val > sell_val * 2:
                    insider_bias = "strong buying"
                elif buy_val > sell_val:
                    insider_bias = "net buying"
                elif sell_val > buy_val * 3:
                    insider_bias = "heavy selling"
                elif sell_val > buy_val:
                    insider_bias = "net selling"

                # Sample recent transactions for narrative
                if type_col:
                    for _, row in recent.head(3).iterrows():
                        txt = str(row.get(type_col, ""))
                        insider_summary.append(txt[:80])

        except Exception as exc:
            logger.debug("insider_transactions error: %s", exc)

        return {
            "n_institutional_holders": n_inst_holders,
            "top_institutional_holder": top_holder,
            "inst_pct_held":           inst_pct_held,
            "insider_bias":            insider_bias,
            "insider_net_value_fmt":   _fmt_b(insider_net_value) if insider_net_value is not None else "N/A",
            "recent_insider_activity": insider_summary,
            "institutional_interest":  ("Very High" if n_inst_holders and n_inst_holders > 1500
                                         else "High"      if n_inst_holders and n_inst_holders > 500
                                         else "Moderate"  if n_inst_holders and n_inst_holders > 100
                                         else "Low"        if n_inst_holders
                                         else "Unknown"),
        }

    # ------------------------------------------------------------------
    # Section F — Fair Value Estimate (DCF-lite)
    # ------------------------------------------------------------------

    def _fair_value(self, cf: pd.DataFrame, fins: pd.DataFrame, info: dict, mkt_cap: float, fin_trends: dict) -> dict:
        """Estimate intrinsic value using FCF × growth multiple."""

        shares = info.get("sharesOutstanding") or 0
        price  = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0

        # FCF
        ocf_series = _safe_series(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex_s    = _safe_series(cf, ["Capital Expenditures", "Capital Expenditure"])

        fcf = None
        if len(ocf_series) >= 1 and len(capex_s) >= 1:
            capex_val = float(capex_s.iloc[0])
            if capex_val > 0:
                capex_val = -capex_val
            fcf = float(ocf_series.iloc[0]) + capex_val

        # Growth rate for multiple selection
        rev_cagr = fin_trends.get("revenue_cagr_3y")
        rev_yoy  = fin_trends.get("revenue_yoy")
        growth_rate = rev_yoy / 100 if rev_yoy is not None else (rev_cagr / 100 if rev_cagr is not None else None)

        # FCF multiple from band table
        low_mult = 15
        high_mult = 20
        if growth_rate is not None:
            for (g_min, g_max, lo, hi) in _FCF_MULT_BANDS:
                if g_min <= growth_rate < g_max:
                    low_mult, high_mult = lo, hi
                    break

        # Quality adjustment (+5% to multiple for fortress BS + high FCF quality)
        op_margin = fin_trends.get("op_margin_latest") or 0
        if op_margin > 25:
            low_mult  = int(low_mult  * 1.05)
            high_mult = int(high_mult * 1.05)

        method = "N/A"
        fv_low = fv_mid = fv_high = None
        fv_per_share_low = fv_per_share_mid = fv_per_share_high = None
        upside_mid = None

        if fcf is not None and fcf > 0 and shares > 0:
            # Use FORWARD FCF: project trailing FCF forward by 1 year of growth
            # This is more realistic — trailing FCF underestimates high-growth companies
            forward_fcf = fcf
            if growth_rate is not None and growth_rate > 0:
                forward_fcf = fcf * (1 + growth_rate)

            fv_low  = forward_fcf * low_mult
            fv_high = forward_fcf * high_mult
            fv_mid  = (fv_low + fv_high) / 2

            fv_per_share_low  = round(fv_low  / shares, 2)
            fv_per_share_mid  = round(fv_mid  / shares, 2)
            fv_per_share_high = round(fv_high / shares, 2)
            method = "DCF-lite (forward FCF × growth multiple)"

            # Sanity check: if analyst consensus is significantly higher than our
            # DCF-lite estimate, blend them — analysts have forward visibility we don't
            analyst_target = info.get("targetMeanPrice")
            if analyst_target and analyst_target > fv_per_share_mid * 1.2:
                # Blend: 40% DCF-lite, 60% analyst (gives credit to street estimates)
                blended = fv_per_share_mid * 0.4 + analyst_target * 0.6
                fv_per_share_mid = round(blended, 2)
                fv_per_share_high = round(max(fv_per_share_high, analyst_target), 2)
                method = "Blended (DCF-lite + analyst consensus)"

            if price > 0:
                upside_mid = round((fv_per_share_mid - price) / price * 100, 1)

        else:
            # Fall back to analyst consensus target
            target_mean = info.get("targetMeanPrice")
            if target_mean:
                fv_per_share_mid = round(float(target_mean), 2)
                method = "Analyst consensus (FCF unavailable)"
                if price > 0:
                    upside_mid = round((fv_per_share_mid - price) / price * 100, 1)

        return {
            "method":             method,
            "fcf_used_fmt":       _fmt_b(fcf),
            "fcf_multiple_range": f"{low_mult}x – {high_mult}x",
            "fair_value_low":     fv_per_share_low,
            "fair_value_mid":     fv_per_share_mid,
            "fair_value_high":    fv_per_share_high,
            "upside_to_fv":       upside_mid,            # %
            "valuation_status":   ("Undervalued"     if upside_mid and upside_mid >  15
                                   else "Fair value"  if upside_mid and upside_mid > -10
                                   else "Overvalued"  if upside_mid is not None
                                   else "Cannot determine"),
        }

    # ------------------------------------------------------------------
    # Section G — Investment Thesis (auto-generated narrative)
    # ------------------------------------------------------------------

    def _investment_thesis(
        self,
        ticker: str,
        price: float,
        info: dict,
        fin_trends: dict,
        cf_quality: dict,
        bs_score: dict,
        fair_val: dict,
        earn_sig: dict,
    ) -> str:
        """
        Generate a 4-6 sentence institutional-quality investment thesis
        derived entirely from computed data — no hard-coded text per stock.
        """
        sentences = []

        # 1. Valuation context
        hi52  = info.get("fiftyTwoWeekHigh")
        lo52  = info.get("fiftyTwoWeekLow")
        fv_mid = fair_val.get("fair_value_mid")

        if hi52 and price and hi52 > 0:
            disc = round((price - hi52) / hi52 * 100, 1)
            if disc < 0:
                sentences.append(
                    f"{ticker} trades at ${price:.2f}, representing a {abs(disc):.0f}% "
                    f"discount to its 52-week high of ${hi52:.2f}."
                )
            else:
                sentences.append(
                    f"{ticker} trades at ${price:.2f}, near its 52-week high of ${hi52:.2f}."
                )
        else:
            sentences.append(f"{ticker} trades at ${price:.2f}.")

        # 2. Growth profile
        rev_yoy   = fin_trends.get("revenue_yoy")
        rev_trend = fin_trends.get("revenue_trend", "")
        rev_cagr  = fin_trends.get("revenue_cagr_3y")
        if rev_yoy is not None:
            trend_desc = "" if rev_trend in ("growing", "flat") else f" ({rev_trend})"
            sentences.append(
                f"Revenue grew {rev_yoy:.0f}% YoY{trend_desc} with a "
                f"3-year CAGR of {rev_cagr:.0f}% — " if rev_cagr else
                f"Revenue grew {rev_yoy:.0f}% YoY{trend_desc}. "
            )
            # Clean trailing ' — ' if not followed by anything
            sentences[-1] = sentences[-1].rstrip(" — ").rstrip().rstrip(",") + "."

        # 3. FCF / quality
        fcf_yield = cf_quality.get("fcf_yield")
        net_cash  = bs_score.get("net_cash")
        bs_label  = bs_score.get("label", "")
        if fcf_yield is not None:
            nc_str = (f" with {_fmt_b((net_cash or 0) * 1e9)} in net {'cash' if (net_cash or 0) > 0 else 'debt'}"
                      if net_cash is not None else "")
            sentences.append(
                f"FCF yield of {fcf_yield:.1f}%{nc_str} provides "
                f"{'strong' if fcf_yield > 4 else 'moderate'} downside protection; "
                f"balance sheet is rated {bs_label}."
            )

        # 4. Fair value / upside
        fv_low  = fair_val.get("fair_value_low")
        fv_high = fair_val.get("fair_value_high")
        upside  = fair_val.get("upside_to_fv")
        mult_rng = fair_val.get("fcf_multiple_range", "")
        if fv_mid and upside is not None:
            if fv_low and fv_high:
                sentences.append(
                    f"We estimate fair value at ${fv_low:.0f}–${fv_high:.0f} based on "
                    f"{mult_rng} forward FCF, implying {upside:+.0f}% upside from current levels."
                )
            else:
                sentences.append(
                    f"Consensus target of ${fv_mid:.0f} implies {upside:+.0f}% upside."
                )

        # 5. Catalyst
        next_earn = earn_sig.get("next_earnings_date")
        rec       = earn_sig.get("recommendation", "").replace("_", " ").title()
        n_analys  = earn_sig.get("n_analysts")
        if next_earn:
            sentences.append(
                f"Key catalyst: upcoming earnings report ({next_earn}) with "
                f"{n_analys or 'N/A'} analysts covering the stock "
                f"({rec} consensus)."
            )
        elif n_analys:
            sentences.append(
                f"{n_analys} analysts cover the stock with a {rec} consensus."
            )

        return " ".join(sentences).replace("  ", " ").strip()

    # ------------------------------------------------------------------
    # Section H — Risk Assessment
    # ------------------------------------------------------------------

    def _risk_assessment(
        self,
        info: dict,
        fin_trends: dict,
        bs_score: dict,
        cf_quality: dict,
        inst_act: dict,
        fair_val: dict,
    ) -> list[str]:
        """Return a list of specific, data-driven risk strings."""

        risks = []
        price = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0

        # Valuation stretch
        pe_fwd = info.get("forwardPE")
        pe_trl = info.get("trailingPE")
        pe = pe_fwd or pe_trl
        if pe and pe > 50:
            risks.append(
                f"Valuation elevated at {pe:.0f}x {'forward' if pe_fwd else 'trailing'} P/E "
                f"— meaningful multiple compression risk in a risk-off environment."
            )
        if fair_val.get("upside_to_fv") is not None and fair_val["upside_to_fv"] < -20:
            risks.append(
                f"Current price appears {abs(fair_val['upside_to_fv']):.0f}% above fair-value "
                f"estimate of ${fair_val.get('fair_value_mid', 'N/A')} — limited margin of safety."
            )

        # Decelerating / declining growth
        if fin_trends.get("revenue_trend") in ("decelerating", "declining"):
            rev_yoy = fin_trends.get("revenue_yoy")
            rev_cagr = fin_trends.get("revenue_cagr_3y")
            risks.append(
                f"Revenue growth {fin_trends['revenue_trend']} "
                f"(YoY {rev_yoy:.0f}% vs 3Y CAGR {rev_cagr:.0f}%) — "
                f"watch for guidance cuts." if (rev_yoy is not None and rev_cagr is not None)
                else f"Revenue trend: {fin_trends['revenue_trend']} — monitor closely."
            )

        # Margin compression
        margin_dir = fin_trends.get("margin_direction")
        margin_pp  = fin_trends.get("margin_expansion_pp")
        if margin_dir == "compressing" and margin_pp is not None:
            risks.append(
                f"Operating margin compressing {abs(margin_pp):.1f}pp vs 3-year average "
                f"— pricing power or cost pressure concern."
            )

        # Leverage / coverage
        int_cov = bs_score.get("interest_coverage")
        net_cash = bs_score.get("net_cash")
        if int_cov is not None and int_cov < 4:
            risks.append(
                f"Interest coverage of {int_cov:.1f}x is thin "
                f"— refinancing risk in a higher-for-longer rate environment."
            )
        if net_cash is not None and net_cash < -5:   # net debt > $5B
            risks.append(
                f"Net debt of {_fmt_b(abs(net_cash) * 1e9)} constrains balance sheet flexibility."
            )

        # Negative / weak FCF
        fcf_yield = cf_quality.get("fcf_yield")
        if fcf_yield is not None and fcf_yield < 0:
            risks.append(
                f"Negative FCF yield of {fcf_yield:.1f}% — company is consuming cash; "
                f"watch cash runway and dilution risk."
            )

        # Low cash conversion
        ccr = cf_quality.get("cash_conversion")
        if ccr is not None and ccr < 50 and ccr > -999:
            risks.append(
                f"Cash conversion ratio of {ccr:.0f}% is low (benchmark >80%) — "
                f"earnings quality concern; accruals may be masking weaker cash generation."
            )

        # Insider selling
        bias = inst_act.get("insider_bias", "")
        if "heavy selling" in bias:
            risks.append(
                "Insiders have been net heavy sellers in the last 90 days "
                "— could signal management confidence concern."
            )

        # 52W proximity
        hi52 = info.get("fiftyTwoWeekHigh")
        if hi52 and price and (price / hi52) > 0.97:
            risks.append(
                f"Stock near 52-week high (${hi52:.2f}) — limited near-term technical headroom; "
                f"breakout required to sustain momentum."
            )

        if not risks:
            risks.append(
                "No major data-driven risk flags identified at current levels; "
                "standard market / macro risks apply."
            )

        return risks

    # ------------------------------------------------------------------
    # Section I — Entry / Target / Stop Framework
    # ------------------------------------------------------------------

    def _trade_framework(self, price: float, mkt_cap: float, fair_val: dict, info: dict) -> dict:
        """Suggest entry, target, stop, and risk/reward parameters."""

        rsi = info.get("rsi") or 50.0   # not always in .info; default neutral
        is_large_cap = mkt_cap >= _LARGE_CAP_THRESHOLD
        stop_pct = _LARGE_CAP_STOP_PCT if is_large_cap else _MID_CAP_STOP_PCT

        # Entry: at market if RSI ≤ 60, else slight discount
        if price <= 0:
            return {"note": "Price unavailable — cannot compute trade framework."}

        entry_price = price
        if rsi > 60:
            entry_price = round(price * 0.98, 2)   # wait for minor pullback

        stop_price   = round(entry_price * (1 + stop_pct), 2)
        risk_per_sh  = round(entry_price - stop_price, 2)

        # Target: more conservative of fair value mid vs analyst consensus
        fv_mid   = fair_val.get("fair_value_mid")
        cons_tgt = info.get("targetMeanPrice")

        candidates = [x for x in [fv_mid, cons_tgt] if x is not None and x > price]
        target_price = round(min(candidates), 2) if candidates else round(price * 1.15, 2)

        reward_per_sh = round(target_price - entry_price, 2)
        rr_ratio      = round(reward_per_sh / risk_per_sh, 1) if risk_per_sh > 0 else None

        return {
            "entry_price":         entry_price,
            "stop_loss":           stop_price,
            "price_target":        target_price,
            "risk_per_share":      risk_per_sh,
            "reward_per_share":    reward_per_sh,
            "risk_reward_ratio":   rr_ratio,
            "stop_basis":          f"{abs(stop_pct)*100:.0f}% from entry "
                                   f"({'large-cap' if is_large_cap else 'mid-cap'} rule)",
            "target_basis":        ("Conservative of DCF-lite vs analyst consensus"
                                    if fv_mid and cons_tgt
                                    else "DCF-lite estimate" if fv_mid
                                    else "Analyst consensus target"),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _safe_info(self, stock: yf.Ticker) -> dict:
        """Fetch .info with graceful fallback to empty dict."""
        try:
            info = stock.info
            return info if isinstance(info, dict) else {}
        except Exception as exc:
            logger.warning("Could not fetch .info for %s: %s", getattr(stock, "ticker", "?"), exc)
            return {}

    def _safe_financials(self, stock: yf.Ticker, stmt: str) -> pd.DataFrame:
        """
        Fetch a financial statement DataFrame with graceful fallback.

        Parameters
        ----------
        stmt : str
            One of 'financials', 'cashflow', 'balance_sheet'.
        """
        try:
            df = getattr(stock, stmt)
            if df is None or not isinstance(df, pd.DataFrame):
                return pd.DataFrame()
            return df
        except Exception as exc:
            logger.debug("Could not fetch .%s: %s", stmt, exc)
            return pd.DataFrame()

    def _research_quality_score(
        self, fins: pd.DataFrame, cf: pd.DataFrame, bs: pd.DataFrame, info: dict
    ) -> int:
        """
        0-100 score indicating how much data was available.
        Higher = more complete research; lower = more data gaps (e.g. ETFs).
        """
        score = 0
        if not fins.empty:  score += 30
        if not cf.empty:    score += 25
        if not bs.empty:    score += 20
        if info.get("marketCap"):               score += 5
        if info.get("targetMeanPrice"):         score += 5
        if info.get("numberOfAnalystOpinions"): score += 5
        if info.get("currentRatio"):            score += 5
        if info.get("fiftyTwoWeekHigh"):        score += 5
        return min(score, 100)
