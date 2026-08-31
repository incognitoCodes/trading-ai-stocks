"""
report_generator.py — Institutional-Grade Daily Research Report Generator.

Produces a JP Morgan-style equity research report combining:
  - Executive Summary with auto-generated market thesis
  - Cross-Asset Dashboard (equities, rates, commodities, FX)
  - Market Regime Assessment (VIX, yield curve, risk appetite)
  - Top Conviction Ideas with risk-reward framework
  - Sector Strategy with rotation signals
  - Thematic Multi-Bagger Opportunities
  - Full Coverage Universe
  - News & Catalysts

DISCLAIMER: Research and technical signals only — not financial advice.
"""

import os
import logging
from datetime import datetime

from research_agents.config import REPORT_DIR, MAX_TOP_PICKS, MAX_SELL_SIGNALS
from research_agents.fundamental_screener import FundamentalScreener

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates institutional-grade HTML research reports."""

    def generate(
        self,
        market_summary: dict,
        technical_results: list[dict],
        fundamental_results: list[dict],
        sector_data: list[dict],
        rotation_signals: dict,
        news_data: dict,
        opportunities: list[dict] = None,
        theme_summaries: list[dict] = None,
        dip_buys: list[dict] = None,
        dip_sells: list[dict] = None,
        deep_research: dict = None,
        backtest_summary: str = None,
        alt_opportunities: list[dict] = None,
    ) -> str:
        """Generate a complete institutional-grade HTML report and save to file."""
        date_str = datetime.now().strftime("%A, %B %d, %Y")
        time_str = datetime.now().strftime("%H:%M:%S")

        # Separate buy / sell / hold signals
        buys = sorted(
            [t for t in technical_results if t and t.get("signal") in ("STRONG_BUY", "BUY")],
            key=lambda x: x.get("composite_score", 0),
            reverse=True,
        )[:MAX_TOP_PICKS]

        sells = sorted(
            [t for t in technical_results if t and t.get("signal") in ("STRONG_SELL", "SELL")],
            key=lambda x: x.get("composite_score", 0),
        )[:MAX_SELL_SIGNALS]

        holds = [t for t in technical_results if t and t.get("signal") == "HOLD"]

        # Build fundamentals lookup
        fund_lookup = {}
        for f in fundamental_results:
            if f:
                fund_lookup[f["ticker"]] = f

        # Generate executive summary
        exec_summary = self._generate_executive_summary(
            market_summary, dip_buys, dip_sells, opportunities,
            buys, sells, sector_data, rotation_signals
        )

        # Market regime
        regime = self._assess_market_regime(market_summary)

        html = self._build_header(date_str, time_str)
        html += self._disclaimer_section()
        html += self._executive_summary_section(exec_summary, regime)
        html += self._cross_asset_dashboard(market_summary, regime)

        # Top Conviction Ideas (dip buys + strong buys)
        if dip_buys:
            html += self._conviction_ideas_section(dip_buys, fund_lookup)

        # Deep Research — Institutional Due Diligence
        if deep_research:
            html += self._deep_research_section(deep_research, dip_buys or [], opportunities or [])

        # Underweight / Sell
        if dip_sells:
            html += self._underweight_section(dip_sells)

        # Multi-Bagger Thematic
        if opportunities:
            html += self._thematic_opportunities_section(opportunities, theme_summaries)

        # Cross-Asset Opportunities (gold / silver / commodities / crypto)
        if alt_opportunities:
            html += self._alt_opportunities_section(alt_opportunities)

        # Sector Strategy
        html += self._sector_strategy_section(sector_data, rotation_signals)

        # Full Coverage Universe
        html += self._coverage_universe_section(technical_results, fund_lookup)

        # News & Catalysts
        html += self._news_catalysts_section(news_data)

        # Backtest Validation (optional)
        if backtest_summary:
            html += (
                '<div class="section"><h2 style="margin-top:0;">'
                'Signal Backtest — Top Picks Validation</h2>'
                '<p style="font-size:12px;color:#666;">Historical performance '
                'of the composite signal on today\'s top-ranked tickers. '
                'Past performance does not guarantee future results.</p>'
                '<pre style="font-size:11px;line-height:1.5;overflow-x:auto;'
                'background:#f8f9fa;border:1px solid #e8e8e8;border-radius:8px;'
                'padding:14px;">'
                f"{backtest_summary}</pre></div>"
            )

        # Footer
        html += self._build_footer(date_str, time_str)

        # Save to file
        os.makedirs(REPORT_DIR, exist_ok=True)
        filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        filepath = os.path.join(REPORT_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"Report saved to {filepath}")

        return html

    # ===================================================================
    # Executive Summary Generation (auto-generated thesis)
    # ===================================================================

    def _generate_executive_summary(
        self, market_summary, dip_buys, dip_sells, opportunities,
        buys, sells, sector_data, rotation_signals
    ) -> list[str]:
        """Auto-generate 4-6 key bullet points summarizing today's thesis."""
        points = []

        # 1. Market direction
        sp500 = market_summary.get("S&P 500", {})
        nasdaq = market_summary.get("NASDAQ", {})
        vix = market_summary.get("VIX (Fear Index)", {})
        tnx = market_summary.get("10-Year Treasury Yield", {})
        dxy = market_summary.get("US Dollar Index", {})
        gold = market_summary.get("Gold Futures", {})
        oil = market_summary.get("Crude Oil (WTI)", {})

        sp_chg = sp500.get("change_pct", 0)
        nq_chg = nasdaq.get("change_pct", 0)
        vix_lvl = vix.get("price", 0)

        if sp_chg > 1:
            points.append(f"<strong>Risk-On Session:</strong> S&P 500 rallied {sp_chg:+.2f}% with NASDAQ {nq_chg:+.2f}%, signaling broad-based buying pressure. Favor beta exposure and cyclical overweights.")
        elif sp_chg < -1:
            points.append(f"<strong>Risk-Off Session:</strong> S&P 500 declined {sp_chg:+.2f}% (NASDAQ {nq_chg:+.2f}%). Defensive positioning and quality bias recommended. Consider opportunistic accumulation in high-conviction names on weakness.")
        elif abs(sp_chg) <= 0.3:
            points.append(f"<strong>Consolidation Phase:</strong> S&P 500 flat at {sp_chg:+.2f}% with NASDAQ {nq_chg:+.2f}%. Markets digesting recent moves. Focus on stock-specific catalysts over directional bets.")
        else:
            direction = "higher" if sp_chg > 0 else "lower"
            points.append(f"<strong>Modest Move {direction.title()}:</strong> S&P 500 {sp_chg:+.2f}%, NASDAQ {nq_chg:+.2f}%. Selective positioning warranted \u2014 focus on conviction ideas with asymmetric risk-reward.")

        # 2. Volatility regime
        if vix_lvl > 30:
            points.append(f"<strong>Elevated Volatility (VIX {vix_lvl:.1f}):</strong> Fear gauge in stress territory. Historically, VIX >30 creates exceptional entry points for quality names. Size positions carefully, deploy capital in tranches, and consider selling premium on high-IV names.")
        elif vix_lvl > 20:
            points.append(f"<strong>Above-Average Volatility (VIX {vix_lvl:.1f}):</strong> Market pricing elevated uncertainty. Favor quality over beta. Options premiums are rich \u2014 consider covered calls and cash-secured puts on conviction holdings.")
        elif vix_lvl > 15:
            points.append(f"<strong>Normal Volatility (VIX {vix_lvl:.1f}):</strong> Healthy risk environment. Standard position sizing and tactical allocation appropriate.")
        else:
            points.append(f"<strong>Complacency Warning (VIX {vix_lvl:.1f}):</strong> Extremely low volatility historically precedes corrections. Consider portfolio hedges and reducing concentrated positions. Cheap protection available.")

        # 3. Rates / Macro context
        tnx_price = tnx.get("price", 0)
        tnx_chg = tnx.get("change_pct", 0)
        dxy_price = dxy.get("price", 0)
        gold_chg = gold.get("change_pct", 0)

        if tnx_price > 4.5:
            points.append(f"<strong>Rates Headwind:</strong> 10Y yield at {tnx_price:.2f}% ({tnx_chg:+.2f}% session). Elevated real rates pressure equity valuations, particularly long-duration growth. Favor cash-flow-positive businesses and value-oriented positioning.")
        elif tnx_price > 4.0:
            points.append(f"<strong>Rates Watch:</strong> 10Y yield at {tnx_price:.2f}% ({tnx_chg:+.2f}% session). Bond market pricing persistent inflation. Growth-at-reasonable-price (GARP) strategy preferred over pure momentum.")
        elif tnx_price < 3.5:
            points.append(f"<strong>Rates Tailwind:</strong> 10Y yield declining to {tnx_price:.2f}%. Falling rates expand equity multiples and favor growth/tech. Increase duration exposure in equity portfolios.")
        else:
            points.append(f"<strong>Rates Neutral:</strong> 10Y yield at {tnx_price:.2f}% ({tnx_chg:+.2f}%). Rates in equilibrium range \u2014 neither tailwind nor headwind for equities. Focus on bottom-up fundamentals.")

        # 4. Dip-buy opportunities
        if dip_buys and len(dip_buys) >= 3:
            top3 = [d["ticker"] for d in dip_buys[:3]]
            avg_score = sum(d["dip_score"] for d in dip_buys[:5]) / min(5, len(dip_buys))
            points.append(f"<strong>Dip-Buy Opportunities ({len(dip_buys)} identified):</strong> Macro-driven dislocations in quality blue-chips. Top ideas: <strong>{', '.join(top3)}</strong> (avg conviction score {avg_score:.0f}/100). These are fundamentally sound businesses trading at a discount to intrinsic value due to broad market factors, not company-specific deterioration.")
        elif dip_buys:
            points.append(f"<strong>Limited Dip Opportunities ({len(dip_buys)}):</strong> Few quality names trading at meaningful discounts. Market near fair value \u2014 be selective and patient with new capital deployment.")

        # 5. Sector rotation
        rotating_in = rotation_signals.get("rotating_in", [])
        rotating_out = rotation_signals.get("rotating_out", [])
        if rotating_in:
            in_names = [r["sector"] for r in rotating_in[:3]]
            points.append(f"<strong>Sector Rotation:</strong> Institutional capital rotating into <strong>{', '.join(in_names)}</strong>. Short-term momentum accelerating relative to broader market. Consider tactical overweight in these sectors.")
        if rotating_out:
            out_names = [r["sector"] for r in rotating_out[:2]]
            if rotating_in:
                points[-1] += f" Rotation out of {', '.join(out_names)} \u2014 reduce exposure."
            else:
                points.append(f"<strong>Sector Weakness:</strong> Capital rotating out of {', '.join(out_names)}. Consider reducing overweight positions in these sectors.")

        # 6. Sell signals warning
        if dip_sells and len(dip_sells) >= 2:
            sell_names = [d["ticker"] for d in dip_sells[:3]]
            points.append(f"<strong>Fundamental Deterioration Alert:</strong> {', '.join(sell_names)} showing weakening business metrics alongside price declines. Unlike macro dips, these reflect genuine earnings/revenue deterioration \u2014 review positions for potential exits.")

        return points

    def _assess_market_regime(self, market_summary: dict) -> dict:
        """Determine current market regime from cross-asset signals."""
        vix = market_summary.get("VIX (Fear Index)", {}).get("price", 20)
        sp_chg = market_summary.get("S&P 500", {}).get("change_pct", 0)
        tnx = market_summary.get("10-Year Treasury Yield", {}).get("price", 4.0)
        gold_chg = market_summary.get("Gold Futures", {}).get("change_pct", 0)
        dxy_chg = market_summary.get("US Dollar Index", {}).get("change_pct", 0)

        # VIX regime
        if vix >= 30:
            vix_regime = "CRISIS"
            vix_label = "Extreme Fear"
            vix_color = "#c62828"
        elif vix >= 22:
            vix_regime = "ELEVATED"
            vix_label = "Elevated Uncertainty"
            vix_color = "#e65100"
        elif vix >= 15:
            vix_regime = "NORMAL"
            vix_label = "Normal"
            vix_color = "#2e7d32"
        else:
            vix_regime = "COMPLACENT"
            vix_label = "Low / Complacent"
            vix_color = "#1565c0"

        # Risk appetite
        if sp_chg > 0.5 and vix < 20:
            risk_appetite = "RISK-ON"
            risk_color = "#2e7d32"
        elif sp_chg < -0.5 or vix > 25:
            risk_appetite = "RISK-OFF"
            risk_color = "#c62828"
        else:
            risk_appetite = "NEUTRAL"
            risk_color = "#555"

        # Rate regime
        if tnx > 4.5:
            rate_regime = "RESTRICTIVE"
        elif tnx > 3.8:
            rate_regime = "NEUTRAL"
        else:
            rate_regime = "ACCOMMODATIVE"

        return {
            "vix_level": vix,
            "vix_regime": vix_regime,
            "vix_label": vix_label,
            "vix_color": vix_color,
            "risk_appetite": risk_appetite,
            "risk_color": risk_color,
            "rate_regime": rate_regime,
            "tnx": tnx,
        }

    # ===================================================================
    # HTML Sections
    # ===================================================================

    def _build_header(self, date_str: str, time_str: str) -> str:
        return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Global Markets Daily \u2014 {date_str}</title>
<style>
  /* === JP Morgan Institutional Theme === */
  :root {{
    --primary: #003A70;
    --primary-light: #00508F;
    --primary-dark: #002347;
    --accent: #C4A35A;
    --accent-light: #F5E6C8;
    --success: #1B7F37;
    --danger: #C62828;
    --warning: #E65100;
    --text: #1A1A2E;
    --text-secondary: #555;
    --text-muted: #888;
    --bg: #F7F8FA;
    --card-bg: #FFFFFF;
    --border: #E0E4E8;
    --border-light: #F0F2F5;
  }}

  * {{ margin: 0; padding: 0; box-sizing: border-box; }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}

  .container {{ max-width: 1100px; margin: 0 auto; padding: 0 16px; }}

  /* Header */
  .report-header {{
    background: linear-gradient(135deg, var(--primary-dark) 0%, var(--primary) 60%, var(--primary-light) 100%);
    color: white;
    padding: 32px 40px;
    border-bottom: 4px solid var(--accent);
  }}
  .report-header .brand {{
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent);
    font-family: 'Helvetica Neue', Arial, sans-serif;
    margin-bottom: 8px;
  }}
  .report-header h1 {{
    font-size: 28px;
    font-weight: 700;
    margin-bottom: 4px;
    letter-spacing: -0.5px;
  }}
  .report-header .subtitle {{
    font-size: 14px;
    opacity: 0.85;
    font-style: italic;
  }}
  .report-header .meta {{
    font-size: 12px;
    opacity: 0.7;
    margin-top: 8px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}

  /* Section */
  .section {{
    background: var(--card-bg);
    border: 1px solid var(--border-light);
    border-radius: 14px;
    margin: 18px auto;
    max-width: 1100px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(16,24,40,0.06);
  }}
  .section-header {{
    background: linear-gradient(135deg, var(--primary-dark), var(--primary));
    color: white;
    padding: 14px 24px;
    font-family: -apple-system, 'Segoe UI', Roboto, Arial, sans-serif;
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    border-left: 4px solid var(--accent);
  }}
  .section-body {{ padding: 22px 24px; }}

  /* Tables */
  table {{ width: 100%; border-collapse: collapse; font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12px; }}
  th {{
    background: #F0F2F5;
    padding: 10px 8px;
    text-align: left;
    font-weight: 600;
    color: var(--primary);
    border-bottom: 2px solid var(--primary);
    font-size: 10px;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    white-space: nowrap;
  }}
  td {{
    padding: 8px;
    border-bottom: 1px solid var(--border-light);
    vertical-align: top;
  }}
  tr:hover {{ background: #FAFBFC; }}

  /* Badges */
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-size: 10px;
    font-weight: 700;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    letter-spacing: 0.3px;
    text-transform: uppercase;
  }}
  .badge-overweight {{ background: #E8F5E9; color: #1B5E20; border: 1px solid #C8E6C9; }}
  .badge-underweight {{ background: #FFEBEE; color: #B71C1C; border: 1px solid #FFCDD2; }}
  .badge-neutral {{ background: #FFF8E1; color: #E65100; border: 1px solid #FFE0B2; }}
  .badge-strong-buy {{ background: #1B7F37; color: white; }}
  .badge-buy {{ background: #4CAF50; color: white; }}
  .badge-hold {{ background: #FF9800; color: white; }}
  .badge-sell {{ background: #F44336; color: white; }}
  .badge-strong-sell {{ background: #B71C1C; color: white; }}

  /* Conviction */
  .conviction-high {{ color: var(--success); font-weight: 700; }}
  .conviction-med {{ color: var(--warning); font-weight: 600; }}
  .conviction-low {{ color: var(--text-muted); }}

  /* Values */
  .positive {{ color: var(--success); font-weight: 600; }}
  .negative {{ color: var(--danger); font-weight: 600; }}
  .muted {{ color: var(--text-muted); }}

  /* Executive Summary */
  .exec-summary {{ font-size: 14px; line-height: 1.8; }}
  .exec-summary li {{
    margin: 10px 0;
    padding-left: 4px;
    list-style: none;
    position: relative;
  }}
  .exec-summary li::before {{
    content: '\u25A0';
    color: var(--accent);
    font-size: 8px;
    position: absolute;
    left: -16px;
    top: 5px;
  }}

  /* Regime indicators */
  .regime-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 12px;
    margin-top: 12px;
  }}
  .regime-card {{
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 12px;
    text-align: center;
  }}
  .regime-card .label {{
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--text-muted);
    font-family: 'Helvetica Neue', Arial, sans-serif;
    margin-bottom: 4px;
  }}
  .regime-card .value {{
    font-size: 22px;
    font-weight: 700;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}
  .regime-card .change {{
    font-size: 12px;
    font-weight: 600;
  }}
  .regime-card .interp {{
    font-size: 10px;
    color: var(--text-secondary);
    margin-top: 4px;
    font-style: italic;
  }}

  /* Conviction cards */
  .idea-card {{
    border: 1px solid var(--border);
    border-left: 5px solid var(--primary);
    border-radius: 4px;
    padding: 18px 20px;
    margin: 14px 0;
    background: white;
  }}
  .idea-card.high-conviction {{ border-left-color: var(--success); }}
  .idea-card.sell-card {{ border-left-color: var(--danger); background: #FFFAFA; }}
  .idea-card .idea-header {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }}
  .idea-card .ticker {{
    font-size: 20px;
    font-weight: 700;
    color: var(--primary);
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}
  .idea-card .name {{
    font-size: 14px;
    color: var(--text-secondary);
  }}
  .idea-card .price {{
    font-size: 16px;
    font-weight: 600;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}
  .idea-card .metrics-row {{
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    font-size: 12px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    color: var(--text-secondary);
    margin: 8px 0;
    padding: 8px 0;
    border-top: 1px solid var(--border-light);
    border-bottom: 1px solid var(--border-light);
  }}
  .idea-card .metrics-row .metric {{
    white-space: nowrap;
  }}
  .idea-card .metrics-row .metric-label {{
    color: var(--text-muted);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  .idea-card .metrics-row .metric-value {{
    font-weight: 600;
    color: var(--text);
  }}
  .idea-card .thesis {{
    font-size: 13px;
    line-height: 1.6;
    margin: 10px 0;
  }}
  .idea-card .thesis li {{
    margin: 4px 0;
    color: var(--text-secondary);
  }}
  .idea-card .thesis li.bullish {{ color: var(--success); }}
  .idea-card .thesis li.bearish {{ color: var(--danger); }}
  .idea-card .risk-reward {{
    display: flex;
    gap: 16px;
    margin-top: 10px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    font-size: 12px;
  }}
  .idea-card .risk-reward .rr-item {{
    padding: 6px 12px;
    border-radius: 3px;
    font-weight: 600;
  }}
  .idea-card .rr-upside {{ background: #E8F5E9; color: #1B5E20; }}
  .idea-card .rr-downside {{ background: #FFEBEE; color: #B71C1C; }}
  .idea-card .rr-ratio {{ background: #E3F2FD; color: #0D47A1; }}

  /* Thematic cards */
  .theme-header {{
    background: linear-gradient(135deg, #F7F8FA, #E8EDF2);
    padding: 14px 18px;
    border-radius: 4px;
    margin: 16px 0 10px 0;
    border-left: 4px solid var(--accent);
  }}
  .theme-header h4 {{
    color: var(--primary);
    font-size: 15px;
    margin-bottom: 4px;
  }}
  .theme-header .desc {{
    font-size: 12px;
    color: var(--text-secondary);
    font-style: italic;
  }}

  /* Sector bars */
  .sector-row {{
    display: flex;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid var(--border-light);
    font-family: 'Helvetica Neue', Arial, sans-serif;
    font-size: 13px;
  }}
  .sector-row .sector-name {{ width: 180px; font-weight: 600; color: var(--text); }}
  .sector-row .bar-container {{ flex: 1; height: 22px; position: relative; background: #F5F6F8; border-radius: 2px; }}
  .sector-row .bar {{ height: 100%; border-radius: 2px; min-width: 2px; position: absolute; }}
  .sector-row .bar-pos {{ background: linear-gradient(90deg, #66BB6A, #2E7D32); left: 50%; }}
  .sector-row .bar-neg {{ background: linear-gradient(90deg, #C62828, #EF5350); right: 50%; }}
  .sector-row .sector-val {{ width: 70px; text-align: right; font-weight: 600; margin-left: 8px; }}
  .sector-row .sector-signal {{ width: 90px; text-align: center; margin-left: 8px; }}

  /* News */
  .news-item {{
    padding: 8px 0;
    border-bottom: 1px solid var(--border-light);
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}
  .news-item:last-child {{ border-bottom: none; }}
  .news-item .headline {{ font-size: 13px; color: var(--text); }}
  .news-item .news-meta {{ font-size: 11px; color: var(--text-muted); margin-top: 2px; }}
  .news-item .ticker-tag {{
    background: var(--primary);
    color: white;
    padding: 1px 6px;
    border-radius: 2px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.5px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}

  /* Disclaimer */
  .disclaimer {{
    background: #FFF8E1;
    border: 1px solid #FFE082;
    border-radius: 4px;
    padding: 12px 20px;
    font-size: 11px;
    color: #5D4037;
    margin: 16px auto;
    max-width: 1100px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}

  /* Footer */
  .report-footer {{
    text-align: center;
    padding: 24px;
    color: var(--text-muted);
    font-size: 11px;
    border-top: 2px solid var(--primary);
    margin-top: 24px;
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }}
  .report-footer .brand {{ color: var(--primary); font-weight: 700; letter-spacing: 1px; }}

  /* Utilities */
  .flex {{ display: flex; }}
  .gap-8 {{ gap: 8px; }}
  .gap-16 {{ gap: 16px; }}
  .mt-8 {{ margin-top: 8px; }}
  .mt-12 {{ margin-top: 12px; }}
  .mb-8 {{ margin-bottom: 8px; }}
  .text-sm {{ font-size: 12px; }}
  .text-xs {{ font-size: 11px; }}
  .sans {{ font-family: 'Helvetica Neue', Arial, sans-serif; }}
</style>
</head>
<body>

<div class="report-header">
  <div class="container">
    <div class="brand">Trading AI Research \u2022 Global Markets</div>
    <h1>Global Markets Daily</h1>
    <div class="subtitle">US Equity Strategy &amp; Tactical Ideas</div>
    <div class="meta">{date_str} | Generated {time_str} SGT | US Market Coverage</div>
  </div>
</div>
"""

    def _disclaimer_section(self) -> str:
        return """
<div class="disclaimer">
  <strong>IMPORTANT DISCLAIMER:</strong> This report is produced by an automated research system for informational purposes only.
  It does NOT constitute investment advice, a solicitation, or a recommendation to buy or sell any security.
  All investment decisions are your sole responsibility. Past performance does not guarantee future results.
  Always conduct your own due diligence and consult a qualified financial advisor before making investment decisions.
</div>
"""

    def _executive_summary_section(self, points: list[str], regime: dict) -> str:
        html = """
<div class="section container">
  <div class="section-header">Executive Summary</div>
  <div class="section-body">
"""
        # Regime badges
        html += '<div style="display:flex; gap:12px; flex-wrap:wrap; margin-bottom:16px;">'
        html += f'<span class="badge" style="background:{regime["risk_color"]}; color:white; font-size:11px; padding:4px 12px;">{regime["risk_appetite"]}</span>'
        html += f'<span class="badge" style="background:{regime["vix_color"]}; color:white; font-size:11px; padding:4px 12px;">VIX: {regime["vix_label"]}</span>'

        rate_color = "#c62828" if regime["rate_regime"] == "RESTRICTIVE" else "#2e7d32" if regime["rate_regime"] == "ACCOMMODATIVE" else "#555"
        html += f'<span class="badge" style="background:{rate_color}; color:white; font-size:11px; padding:4px 12px;">Rates: {regime["rate_regime"]}</span>'
        html += '</div>'

        html += '<ul class="exec-summary" style="padding-left:20px;">'
        for point in points:
            html += f"<li>{point}</li>"
        html += "</ul>"

        html += "</div></div>"
        return html

    def _cross_asset_dashboard(self, market_summary: dict, regime: dict) -> str:
        """Cross-asset overview with interpretation."""
        html = """
<div class="section container">
  <div class="section-header">Cross-Asset Dashboard</div>
  <div class="section-body">
    <div class="regime-grid">
"""
        # Define display order and interpretations
        assets = [
            ("S&P 500", "Broad Market", "spx"),
            ("NASDAQ", "Growth/Tech", "nq"),
            ("Dow Jones", "Blue-Chip", "djia"),
            ("Russell 2000", "Small-Cap", "rut"),
            ("VIX (Fear Index)", "Volatility", "vix"),
            ("10-Year Treasury Yield", "Rates", "tnx"),
            ("Gold Futures", "Safe Haven", "gold"),
            ("Crude Oil (WTI)", "Energy", "oil"),
            ("US Dollar Index", "Currency", "dxy"),
            ("Bitcoin", "Digital Assets", "btc"),
        ]

        for name, category, _ in assets:
            data = market_summary.get(name, {})
            price = data.get("price", 0)
            change = data.get("change_pct", 0)

            if name == "VIX (Fear Index)":
                # VIX interpretation
                if price > 30:
                    interp = "Extreme fear \u2014 contrarian buy signal"
                elif price > 22:
                    interp = "Elevated uncertainty"
                elif price > 15:
                    interp = "Normal risk environment"
                else:
                    interp = "Complacency \u2014 hedge"
            elif name == "10-Year Treasury Yield":
                if price > 4.5:
                    interp = "Restrictive \u2014 headwind for equities"
                elif price > 3.8:
                    interp = "Neutral range"
                else:
                    interp = "Accommodative \u2014 equity tailwind"
            elif name == "Gold Futures":
                if change > 1:
                    interp = "Safe-haven demand rising"
                elif change < -1:
                    interp = "Risk appetite improving"
                else:
                    interp = "Stable store of value"
            elif name == "US Dollar Index":
                if change > 0.5:
                    interp = "Dollar strength \u2014 EM headwind"
                elif change < -0.5:
                    interp = "Dollar weakness \u2014 EM tailwind"
                else:
                    interp = "Range-bound"
            else:
                if change > 1:
                    interp = "Strong momentum"
                elif change < -1:
                    interp = "Under pressure"
                else:
                    interp = "Consolidating"

            chg_css = "positive" if change >= 0 else "negative"
            arrow = "+" if change >= 0 else ""

            # Format price based on asset type
            if name == "10-Year Treasury Yield":
                price_fmt = f"{price:.2f}%"
            elif name == "VIX (Fear Index)":
                price_fmt = f"{price:.1f}"
            elif price > 10000:
                price_fmt = f"{price:,.0f}"
            elif price > 100:
                price_fmt = f"{price:,.2f}"
            else:
                price_fmt = f"{price:,.2f}"

            html += f"""
      <div class="regime-card">
        <div class="label">{category}</div>
        <div class="value">{price_fmt}</div>
        <div class="change {chg_css}">{arrow}{change:.2f}%</div>
        <div class="interp">{interp}</div>
      </div>"""

        html += """
    </div>
  </div>
</div>"""
        return html

    def _conviction_ideas_section(self, dip_buys: list, fund_lookup: dict) -> str:
        """Top conviction buy ideas with full risk-reward framework."""
        html = """
<div class="section container">
  <div class="section-header">Top Conviction Ideas \u2014 Overweight</div>
  <div class="section-body">
    <p class="text-sm sans" style="color:var(--text-secondary); margin-bottom:16px;">
      Blue-chip equities exhibiting macro-driven dislocations with intact fundamentals.
      These names are trading below intrinsic value due to broad market factors (tariffs, geopolitical risk,
      monetary policy uncertainty) \u2014 not company-specific deterioration. Sized for conviction-weighted
      accumulation.
    </p>
"""
        for i, d in enumerate(dip_buys[:15]):
            # Conviction level
            score = d.get("dip_score", 0)
            if score >= 70:
                conviction = "HIGH"
                conv_css = "conviction-high"
                card_class = "idea-card high-conviction"
            elif score >= 45:
                conviction = "MEDIUM"
                conv_css = "conviction-med"
                card_class = "idea-card"
            else:
                conviction = "LOW"
                conv_css = "conviction-low"
                card_class = "idea-card"

            # Risk-reward calc
            current = d.get("current_price", 0) or 0
            target = d.get("analyst_target")
            upside_pct = ((target - current) / current * 100) if target and current else None

            # Downside estimate (use 52W low proximity or 10% below)
            pct_from_high = d.get("pct_from_52w_high", 0) or 0

            # Fundamental metrics
            cap_str = f"${d['market_cap']/1e9:.0f}B" if d.get('market_cap') and d['market_cap'] > 0 else "N/A"
            rev_str = f"{d['revenue_growth']*100:+.0f}%" if d.get('revenue_growth') is not None else "N/A"
            earn_str = f"{d['earnings_growth']*100:+.0f}%" if d.get('earnings_growth') is not None else "N/A"
            margin_str = f"{d['profit_margin']*100:.0f}%" if d.get('profit_margin') is not None else "N/A"
            rsi_val = d.get('rsi', 0)

            # Fund quality from fund_lookup
            fund = fund_lookup.get(d['ticker'], {})
            pe_fwd = fund.get("pe_forward") or fund.get("pe_trailing")
            pe_str = f"{pe_fwd:.1f}x" if pe_fwd else "N/A"
            roe = fund.get("roe")
            roe_str = f"{roe*100:.0f}%" if roe is not None else "N/A"
            de = fund.get("debt_to_equity")
            de_str = f"{de:.0f}%" if de is not None else "N/A"

            html += f"""
    <div class="{card_class}">
      <div class="idea-header">
        <span class="ticker">{d['ticker']}</span>
        <span class="name">{d.get('name', d['ticker'])}</span>
        <span class="price">${current:,.2f}</span>
        <span class="badge badge-overweight">OVERWEIGHT</span>
        <span class="{conv_css} sans text-xs">Conviction: {conviction} ({score}/100)</span>
      </div>

      <div class="metrics-row">
        <div class="metric"><span class="metric-label">Mkt Cap</span><br><span class="metric-value">{cap_str}</span></div>
        <div class="metric"><span class="metric-label">Fwd P/E</span><br><span class="metric-value">{pe_str}</span></div>
        <div class="metric"><span class="metric-label">Rev Growth</span><br><span class="metric-value">{rev_str}</span></div>
        <div class="metric"><span class="metric-label">EPS Growth</span><br><span class="metric-value">{earn_str}</span></div>
        <div class="metric"><span class="metric-label">Net Margin</span><br><span class="metric-value">{margin_str}</span></div>
        <div class="metric"><span class="metric-label">ROE</span><br><span class="metric-value">{roe_str}</span></div>
        <div class="metric"><span class="metric-label">D/E</span><br><span class="metric-value">{de_str}</span></div>
        <div class="metric"><span class="metric-label">RSI</span><br><span class="metric-value">{rsi_val:.0f}</span></div>
        <div class="metric"><span class="metric-label">From 52W High</span><br><span class="metric-value negative">{pct_from_high:+.1f}%</span></div>
      </div>"""

            # Insights as thesis
            insights = d.get("insights", [])
            risks = d.get("risk_factors", [])
            if insights or risks:
                html += '<ul class="thesis">'
                for ins in insights[:5]:
                    html += f'<li class="bullish">+ {ins}</li>'
                for r in risks[:2]:
                    html += f'<li class="bearish">- {r}</li>'
                html += '</ul>'

            # Risk-reward bar
            html += '<div class="risk-reward">'
            if upside_pct is not None:
                html += f'<span class="rr-item rr-upside">Target ${target:.0f} ({upside_pct:+.0f}% upside)</span>'
            ret_1w = d.get("return_1w", 0)
            ret_1m = d.get("return_1m", 0)
            html += f'<span class="rr-item rr-downside">1W: {ret_1w:+.1f}% | 1M: {ret_1m:+.1f}%</span>'
            if upside_pct is not None and ret_1m != 0:
                rr_ratio = abs(upside_pct / ret_1m) if ret_1m != 0 else 0
                if rr_ratio > 0:
                    html += f'<span class="rr-item rr-ratio">R:R {rr_ratio:.1f}x</span>'
            html += '</div>'

            html += '</div>'

        html += "</div></div>"
        return html

    def _deep_research_section(self, deep_research: dict, dip_buys: list, opportunities: list) -> str:
        """Institutional deep-dive research notes for top picks."""
        # Filter to stocks that have actual research (no errors)
        valid = {t: r for t, r in deep_research.items()
                 if isinstance(r, dict) and "error" not in r and r.get("research_quality_score", 0) >= 30}
        if not valid:
            return ""

        # Order: dip buys first, then opportunities
        ordered_tickers = []
        seen = set()
        for d in dip_buys:
            t = d["ticker"]
            if t in valid and t not in seen:
                ordered_tickers.append(t)
                seen.add(t)
        for o in opportunities:
            t = o["ticker"]
            if t in valid and t not in seen:
                ordered_tickers.append(t)
                seen.add(t)
        # Add remaining
        for t in valid:
            if t not in seen:
                ordered_tickers.append(t)

        html = """
<div class="section container">
  <div class="section-header">Institutional Research Notes \u2014 Deep Due Diligence</div>
  <div class="section-body">
    <p class="text-sm sans" style="color:var(--text-secondary); margin-bottom:16px;">
      In-depth fundamental research on our highest-conviction ideas. Each stock has been
      subjected to multi-year financial analysis, balance sheet stress testing, cash flow
      quality assessment, and fair value estimation \u2014 the same rigor applied by
      institutional equity research desks.
    </p>
"""
        for ticker in ordered_tickers[:15]:
            r = valid[ticker]
            price = r.get("price", 0)
            mcap_fmt = r.get("market_cap_fmt", "N/A")

            # Financial trends
            ft = r.get("financial_trends", {})
            rev_trend = ft.get("revenue_trend", "N/A")
            rev_yoy = ft.get("revenue_yoy")
            rev_cagr = ft.get("revenue_cagr_3y")
            margin_dir = ft.get("margin_direction", "N/A")

            # Balance sheet
            bs = r.get("balance_sheet_score", {})
            bs_score = bs.get("score", "N/A")
            bs_label = bs.get("label", "N/A")
            net_cash = bs.get("net_cash")

            # Cash flow
            cf = r.get("cashflow_quality", {})
            fcf_yield = cf.get("fcf_yield")
            fcf_margin = cf.get("fcf_margin")
            cash_conv = cf.get("cash_conversion")
            cf_label = cf.get("quality_label", "N/A")

            # Fair value
            fv = r.get("fair_value", {})
            fv_low = fv.get("fair_value_low")
            fv_mid = fv.get("fair_value_mid")
            fv_high = fv.get("fair_value_high")
            fv_upside = fv.get("upside_to_fv")
            fv_status = fv.get("valuation_status", "N/A")
            fv_method = fv.get("method", "")

            # Trade framework
            tf = r.get("trade_framework", {})
            entry = tf.get("entry_price")
            stop = tf.get("stop_loss")
            target = tf.get("price_target")
            rr = tf.get("risk_reward_ratio")

            # Thesis and risks
            thesis = r.get("investment_thesis", "")
            risks = r.get("risks", [])

            # Earnings
            earn = r.get("earnings_signals", {})
            next_earn = earn.get("next_earnings_date", "")

            # Institutional
            inst = r.get("institutional_activity", {})
            insider_bias = inst.get("insider_bias", "")

            # Color-code valuation status
            if fv_status == "Undervalued":
                val_css = "positive"
            elif fv_status == "Overvalued":
                val_css = "negative"
            else:
                val_css = ""

            # Format optional values
            rev_yoy_str = f"{rev_yoy:.0f}%" if rev_yoy is not None else "N/A"
            rev_cagr_str = f"{rev_cagr:.0f}%" if rev_cagr is not None else "N/A"
            fcf_yield_str = f"{fcf_yield:.1f}%" if fcf_yield is not None else "N/A"
            fcf_margin_str = f"{fcf_margin:.0f}%" if fcf_margin is not None else "N/A"
            cash_conv_str = f"{cash_conv:.0f}%" if cash_conv is not None else "N/A"
            net_cash_str = f"${net_cash:.1f}B" if net_cash is not None else "N/A"

            fv_range_str = ""
            if fv_low and fv_high:
                fv_range_str = f"${fv_low:.0f} \u2013 ${fv_high:.0f}"
            elif fv_mid:
                fv_range_str = f"${fv_mid:.0f}"

            fv_upside_str = f"{fv_upside:+.0f}%" if fv_upside is not None else "N/A"

            entry_str = f"${entry:.2f}" if entry else "N/A"
            stop_str = f"${stop:.2f}" if stop else "N/A"
            target_str = f"${target:.2f}" if target else "N/A"
            rr_str = f"{rr:.1f}x" if rr else "N/A"
            earn_div = f'<div class="text-xs sans muted">\U0001F4C5 Next Earnings: {next_earn}</div>' if next_earn else ""
            insider_div = f'<div class="text-xs sans muted">Insider: {insider_bias}</div>' if insider_bias else ""

            html += f"""
    <div class="idea-card" style="border-left:4px solid var(--accent-gold); margin-bottom:20px;">
      <div class="idea-header" style="margin-bottom:8px;">
        <span class="ticker">{ticker}</span>
        <span class="price">${price:,.2f}</span>
        <span class="muted sans text-xs">{mcap_fmt}</span>
        <span class="badge {'badge-overweight' if fv_status == 'Undervalued' else 'badge-neutral' if fv_status == 'Fair value' else 'badge-underweight'}">{fv_status.upper()}</span>
      </div>

      <div style="background:var(--bg-secondary); padding:12px 16px; border-radius:6px; margin-bottom:12px; font-family:Georgia,serif; font-size:14px; line-height:1.7; color:var(--text-primary);">
        {thesis}
      </div>

      <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--border); border-radius:6px; overflow:hidden; margin-bottom:12px;">
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Rev Growth (YoY)</div>
          <div style="font-weight:700; font-size:15px;">{rev_yoy_str}</div>
          <div class="text-xs muted">3Y CAGR: {rev_cagr_str}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">FCF Yield</div>
          <div style="font-weight:700; font-size:15px;">{fcf_yield_str}</div>
          <div class="text-xs muted">Margin: {fcf_margin_str}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Balance Sheet</div>
          <div style="font-weight:700; font-size:15px;">{bs_label}</div>
          <div class="text-xs muted">Net: {net_cash_str} | Score: {bs_score}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Fair Value</div>
          <div style="font-weight:700; font-size:15px;" class="{val_css}">{fv_range_str}</div>
          <div class="text-xs muted">Upside: {fv_upside_str}</div>
        </div>
      </div>

      <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--border); border-radius:6px; overflow:hidden; margin-bottom:12px;">
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Cash Conversion</div>
          <div style="font-weight:700;">{cash_conv_str}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Revenue Trend</div>
          <div style="font-weight:700;">{rev_trend.title()}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">Margins</div>
          <div style="font-weight:700;">{margin_dir.title()}</div>
        </div>
        <div style="background:var(--bg-primary); padding:10px; text-align:center;">
          <div class="text-xs muted" style="margin-bottom:4px;">CF Quality</div>
          <div style="font-weight:700;">{cf_label}</div>
        </div>
      </div>

      <div style="display:flex; gap:16px; margin-bottom:10px; padding:8px 12px; background:#0a2e14; border-radius:6px;">
        <div class="text-xs sans" style="color:#4caf50;"><strong>ENTRY:</strong> {entry_str}</div>
        <div class="text-xs sans" style="color:#f44336;"><strong>STOP:</strong> {stop_str}</div>
        <div class="text-xs sans" style="color:#2196f3;"><strong>TARGET:</strong> {target_str}</div>
        <div class="text-xs sans" style="color:var(--accent-gold);"><strong>R:R</strong> {rr_str}</div>
        {earn_div}
        {insider_div}
      </div>"""

            if risks:
                html += '<div style="margin-top:6px;"><span class="text-xs" style="color:var(--danger); font-weight:600;">KEY RISKS:</span>'
                html += '<ul class="thesis" style="margin-top:4px;">'
                for risk in risks[:3]:
                    html += f'<li class="bearish" style="font-size:12px;">{risk}</li>'
                html += '</ul></div>'

            html += '</div>'

        html += "</div></div>"
        return html

    def _underweight_section(self, dip_sells: list) -> str:
        """Stocks with fundamental deterioration - sell/avoid."""
        html = """
<div class="section container">
  <div class="section-header">Underweight / Sell \u2014 Fundamental Deterioration</div>
  <div class="section-body">
    <p class="text-sm sans" style="color:var(--text-secondary); margin-bottom:16px;">
      Blue-chip names where price declines are accompanied by weakening business fundamentals.
      Unlike macro-driven dips on quality names, these stocks show genuine revenue/earnings
      deterioration \u2014 the decline may be justified. Consider reducing positions or avoiding new exposure.
    </p>
"""
        for d in dip_sells[:10]:
            rev_str = f"{d['revenue_growth']*100:+.0f}%" if d.get('revenue_growth') is not None else "N/A"
            earn_str = f"{d['earnings_growth']*100:+.0f}%" if d.get('earnings_growth') is not None else "N/A"
            current = d.get("current_price", 0) or 0

            html += f"""
    <div class="idea-card sell-card">
      <div class="idea-header">
        <span class="ticker" style="color:var(--danger);">{d['ticker']}</span>
        <span class="name">{d.get('name', d['ticker'])}</span>
        <span class="price">${current:,.2f}</span>
        <span class="badge badge-underweight">UNDERWEIGHT</span>
        <span class="negative sans text-xs">Sell Score: {d['sell_score']}/100</span>
      </div>

      <div class="metrics-row">
        <div class="metric"><span class="metric-label">RSI</span><br><span class="metric-value">{d.get('rsi', 0):.0f}</span></div>
        <div class="metric"><span class="metric-label">Rev Growth</span><br><span class="metric-value negative">{rev_str}</span></div>
        <div class="metric"><span class="metric-label">EPS Growth</span><br><span class="metric-value negative">{earn_str}</span></div>
        <div class="metric"><span class="metric-label">1M Return</span><br><span class="metric-value negative">{d.get('return_1m', 0):+.1f}%</span></div>
        <div class="metric"><span class="metric-label">From 52W High</span><br><span class="metric-value negative">{d.get('pct_from_52w_high', 0):+.0f}%</span></div>
        <div class="metric"><span class="metric-label">Quality</span><br><span class="metric-value">{d.get('fund_quality', 'N/A')}</span></div>
      </div>"""

            if d.get("insights"):
                html += '<ul class="thesis">'
                for ins in d["insights"][:4]:
                    html += f'<li class="bearish">- {ins}</li>'
                html += '</ul>'

            html += '</div>'

        html += "</div></div>"
        return html

    def _thematic_opportunities_section(self, opportunities: list, theme_summaries: list = None) -> str:
        """Multi-bagger thematic ideas with secular demand thesis."""
        html = """
<div class="section container">
  <div class="section-header">Thematic Opportunities \u2014 Secular Growth Catalysts</div>
  <div class="section-body">
    <p class="text-sm sans" style="color:var(--text-secondary); margin-bottom:16px;">
      Stocks positioned for outsized returns driven by structural demand themes.
      These are secular tailwinds (AI infrastructure, energy transition, defense spending)
      where revenue acceleration and supply constraints create asymmetric upside.
      Multi-year investment horizons recommended.
    </p>
"""
        # Theme overview
        if theme_summaries:
            html += '<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap:12px; margin-bottom:20px;">'
            for ts in theme_summaries:
                html += f"""
        <div class="theme-header">
          <h4>{ts['name']} <span class="muted text-xs">({ts['num_stocks']} names)</span></h4>
          <div class="desc">{'; '.join(ts.get('top_drivers', [])[:2])}</div>
        </div>"""
            html += '</div>'

        # Top opportunities
        for opp in opportunities[:15]:
            score = opp.get("opportunity_score", 0)
            if score >= 60:
                conv = "HIGH"
                conv_css = "conviction-high"
            elif score >= 35:
                conv = "MEDIUM"
                conv_css = "conviction-med"
            else:
                conv = "LOW"
                conv_css = "conviction-low"

            price = opp.get("current_price")
            price_str = f"${price:,.2f}" if price else "N/A"
            ret_1y = opp.get("return_1y")
            ret_str = f"{ret_1y:+.0f}%" if ret_1y is not None else "N/A"
            rev_g = opp.get("revenue_growth")
            rev_str = f"{rev_g*100:.0f}%" if rev_g is not None else "N/A"
            target = opp.get("analyst_target")
            target_str = f"${target:.0f}" if target else "N/A"
            upside = ((target - price) / price * 100) if target and price else None

            signal = opp.get("signal", "N/A")
            signal_css = f"badge-{signal.lower().replace('_', '-')}" if signal not in ("N/A", "") else ""

            html += f"""
    <div class="idea-card" style="border-left-color:var(--accent);">
      <div class="idea-header">
        <span class="ticker">{opp['ticker']}</span>
        <span class="price">{price_str}</span>
        <span class="badge" style="background:var(--accent-light); color:#6D4C00; border:1px solid var(--accent);">{opp['theme']}</span>
        {f'<span class="badge {signal_css}">{signal}</span>' if signal_css else ''}
        <span class="{conv_css} sans text-xs">Score: {score}/100</span>
      </div>

      <div class="metrics-row">
        <div class="metric"><span class="metric-label">Rev Growth</span><br><span class="metric-value">{rev_str}</span></div>
        <div class="metric"><span class="metric-label">1Y Return</span><br><span class="metric-value">{ret_str}</span></div>
        <div class="metric"><span class="metric-label">Target</span><br><span class="metric-value">{target_str}</span></div>
        {f'<div class="metric"><span class="metric-label">Upside</span><br><span class="metric-value positive">{upside:+.0f}%</span></div>' if upside is not None else ''}
        <div class="metric"><span class="metric-label">Quality</span><br><span class="metric-value">{opp.get("fund_quality", "N/A")}</span></div>
      </div>

      <div class="thesis" style="font-style:italic; color:var(--text-secondary); margin:8px 0;">
        {opp.get('thesis', '')}
      </div>"""

            signals = opp.get("multibagger_signals", [])
            risks = opp.get("risk_factors", [])
            if signals or risks:
                html += '<ul class="thesis">'
                for s in signals[:3]:
                    html += f'<li class="bullish">+ {s}</li>'
                for r in risks[:2]:
                    html += f'<li class="bearish">- {r}</li>'
                html += '</ul>'

            html += '</div>'

        html += "</div></div>"
        return html

    def _sector_strategy_section(self, sector_data: list, rotation: dict) -> str:
        """Sector allocation strategy with rotation signals."""
        html = """
<div class="section container">
  <div class="section-header">Sector Strategy &amp; Rotation</div>
  <div class="section-body">
"""
        # Sort by 1M performance
        sorted_sectors = sorted(
            sector_data,
            key=lambda x: x["performance"].get("1m", 0),
            reverse=True,
        )
        max_abs = max(abs(s["performance"].get("1m", 0)) for s in sorted_sectors) if sorted_sectors else 1

        # Sector table
        html += """<table>
        <tr>
          <th>Sector</th><th>ETF</th><th>Price</th>
          <th>1W</th><th>1M</th><th>3M</th><th>6M</th><th>1Y</th>
          <th>vs SPY</th><th>Momentum</th><th>View</th>
        </tr>"""

        rotating_in_etfs = {r["etf"] for r in rotation.get("rotating_in", [])}
        rotating_out_etfs = {r["etf"] for r in rotation.get("rotating_out", [])}

        for s in sorted_sectors:
            perf = s["performance"]
            rs = s.get("relative_strength_vs_spy")
            mom = s.get("momentum", "N/A")

            # Determine tactical view
            if s["etf"] in rotating_in_etfs:
                view = '<span class="badge badge-overweight">OW</span>'
            elif s["etf"] in rotating_out_etfs:
                view = '<span class="badge badge-underweight">UW</span>'
            else:
                view = '<span class="badge badge-neutral">N</span>'

            def fmt_ret(val):
                if val is None:
                    return '<td class="muted">-</td>'
                css = "positive" if val >= 0 else "negative"
                return f'<td class="{css}">{val:+.1f}%</td>'

            rs_str = f'{rs:+.1f}%' if rs is not None else '-'
            rs_css = "positive" if rs and rs > 0 else "negative" if rs and rs < 0 else "muted"
            mom_css = "positive" if mom == "BULLISH" else "negative" if mom == "BEARISH" else "muted"

            html += f"""<tr>
              <td><strong>{s['sector']}</strong></td>
              <td class="muted">{s['etf']}</td>
              <td>${s['price']:,.2f}</td>
              {fmt_ret(perf.get('1w'))}
              {fmt_ret(perf.get('1m'))}
              {fmt_ret(perf.get('3m'))}
              {fmt_ret(perf.get('6m'))}
              {fmt_ret(perf.get('1y'))}
              <td class="{rs_css}">{rs_str}</td>
              <td class="{mom_css}">{mom}</td>
              <td>{view}</td>
            </tr>"""

        html += "</table>"

        # Rotation commentary
        rotating_in = rotation.get("rotating_in", [])
        rotating_out = rotation.get("rotating_out", [])

        if rotating_in or rotating_out:
            html += '<div style="margin-top:16px; padding-top:16px; border-top:1px solid var(--border);">'
            html += '<h4 class="sans" style="font-size:13px; color:var(--primary); margin-bottom:8px;">Rotation Signals</h4>'

            if rotating_in:
                html += '<p class="text-sm sans" style="margin:6px 0;"><span class="positive">Capital Rotating IN:</span> '
                parts = []
                for r in rotating_in[:4]:
                    parts.append(f'{r["sector"]} ({r["etf"]}: 1W {r["1w_return"]:+.1f}% vs 1M {r["1m_return"]:+.1f}%)')
                html += ', '.join(parts) + '</p>'

            if rotating_out:
                html += '<p class="text-sm sans" style="margin:6px 0;"><span class="negative">Capital Rotating OUT:</span> '
                parts = []
                for r in rotating_out[:4]:
                    parts.append(f'{r["sector"]} ({r["etf"]}: 1W {r["1w_return"]:+.1f}% vs 1M {r["1m_return"]:+.1f}%)')
                html += ', '.join(parts) + '</p>'

            html += '</div>'

        html += "</div></div>"
        return html

    def _coverage_universe_section(self, technical_results: list, fund_lookup: dict) -> str:
        """Full watchlist with comprehensive metrics."""
        valid = [t for t in technical_results if t is not None]
        if not valid:
            return ""

        html = """
<div class="section container">
  <div class="section-header">Full Coverage Universe</div>
  <div class="section-body">
    <table>
      <tr>
        <th>Ticker</th><th>Price</th><th>Day</th><th>Signal</th>
        <th>Score</th><th>RSI</th><th>Trend</th>
        <th>1W</th><th>1M</th><th>3M</th><th>52W High</th>
        <th>Quality</th><th>Fwd P/E</th><th>Rev Gr</th>
      </tr>"""

        sorted_results = sorted(valid, key=lambda x: x.get("composite_score", 0), reverse=True)
        for t in sorted_results:
            ticker = t["ticker"]
            signal = t.get("signal", "HOLD")
            signal_css = f"badge-{signal.lower().replace('_', '-')}"
            fund = fund_lookup.get(ticker, {})
            fund_quality = fund.get("quality", "\u2014")
            day_chg = t.get("daily_change_pct", 0)
            day_css = "positive" if day_chg >= 0 else "negative"
            pe = fund.get("pe_forward") or fund.get("pe_trailing")
            pe_str = f"{pe:.1f}" if pe else "\u2014"
            rev_g = fund.get("revenue_growth")
            rev_str = f"{rev_g*100:+.0f}%" if rev_g is not None else "\u2014"

            def fmt_val(val):
                if val is None:
                    return '<td class="muted">\u2014</td>'
                css = "positive" if val >= 0 else "negative"
                return f'<td class="{css}">{val:+.1f}%</td>'

            emdash = "\u2014"
            rsi_val = t.get('rsi', emdash)
            trend_val = t.get('trend', emdash)

            # Quality badge
            q_lower = fund_quality.lower()
            if q_lower == "excellent":
                q_badge = "badge-overweight"
            elif q_lower == "good":
                q_badge = "badge-overweight"
            elif q_lower == "fair":
                q_badge = "badge-neutral"
            elif q_lower == "poor":
                q_badge = "badge-underweight"
            else:
                q_badge = ""

            html += f"""<tr>
              <td><strong>{ticker}</strong></td>
              <td>${t['current_price']:,.2f}</td>
              <td class="{day_css}">{day_chg:+.2f}%</td>
              <td><span class="badge {signal_css}">{signal}</span></td>
              <td>{t.get('composite_score', 0)}</td>
              <td>{rsi_val}</td>
              <td class="text-xs">{trend_val}</td>
              {fmt_val(t.get('return_1w'))}
              {fmt_val(t.get('return_1m'))}
              {fmt_val(t.get('return_3m'))}
              {fmt_val(t.get('pct_from_52w_high'))}
              <td><span class="badge {q_badge}">{fund_quality}</span></td>
              <td>{pe_str}</td>
              <td>{rev_str}</td>
            </tr>"""

        html += "</table></div></div>"
        return html

    def _news_catalysts_section(self, news_data: dict) -> str:
        """Key news and catalysts."""
        html = """
<div class="section container">
  <div class="section-header">News &amp; Catalysts</div>
  <div class="section-body">
"""
        # Collect and rank by sentiment impact
        all_items = []
        for ticker, items in news_data.items():
            for item in items:
                all_items.append(item)

        sorted_news = sorted(all_items, key=lambda x: abs(x.get("sentiment_score", 0)), reverse=True)
        shown = set()
        count = 0

        for item in sorted_news:
            if count >= 25:
                break
            title = item.get("title", "").strip()
            if not title or title.lower() in shown:
                continue
            shown.add(title.lower())
            count += 1

            sent = item.get("sentiment_score", 0)
            label = item.get("sentiment_label", "NEUTRAL")
            ticker = item.get("ticker", "")
            source = item.get("source", "")
            date = item.get("date", "")

            if sent > 0.1:
                sent_css = "positive"
            elif sent < -0.1:
                sent_css = "negative"
            else:
                sent_css = "muted"

            html += f"""
    <div class="news-item">
      <div class="headline">
        <span class="ticker-tag">{ticker}</span>
        {title}
        <span class="{sent_css} text-xs sans">({label})</span>
      </div>
      <div class="news-meta">{source} | {date}</div>
    </div>"""

        html += "</div></div>"
        return html

    def _alt_opportunities_section(self, groups: list[dict]) -> str:
        """Cross-asset opportunities beyond equities (metals/commodities/crypto)."""
        try:
            from research_agents.alt_opportunities import RESEARCH_ASOF
        except Exception:
            RESEARCH_ASOF = ""

        def _col(v, suffix="%"):
            if v is None:
                return '<span class="muted">—</span>'
            cls = "positive" if v >= 0 else "negative"
            return f'<span class="{cls}">{v:+.1f}{suffix}</span>'

        body = (
            '<p style="font-size:12.5px;color:var(--text-secondary);margin-bottom:14px;">'
            'Diversifiers beyond equities — precious metals, commodities and crypto '
            'tradable on MooMoo. Momentum is live; the "why now" read is research-grounded'
            + (f' (as of {RESEARCH_ASOF})' if RESEARCH_ASOF else '')
            + '. Educational context, not advice.</p>'
        )
        for g in groups:
            rows = ""
            for r in g["instruments"]:
                trend_color = {"Uptrend": "var(--success)", "Downtrend": "var(--danger)"}.get(
                    r["trend"], "var(--text-muted)")
                pos = f'{r["pos52"]}%' if r.get("pos52") is not None else "—"
                rows += f"""
      <tr>
        <td><strong>{r['ticker']}</strong><br><span class="muted" style="font-size:10px;">{r['kind']}</span></td>
        <td>${r['price']:,.2f}<br>{_col(r['day_pct'])}</td>
        <td>{_col(r.get('ret_1m'))}</td>
        <td>{_col(r.get('ret_3m'))}</td>
        <td>{_col(r.get('ret_1y'))}</td>
        <td style="color:{trend_color};font-weight:700;">{r['trend']}</td>
        <td>{pos}</td>
        <td style="font-size:11.5px;color:var(--text-secondary);line-height:1.5;">{r['insight']}</td>
      </tr>"""
            body += f"""
    <div style="margin:16px 0 6px;font-size:15px;font-weight:700;color:var(--primary);">
      {g['icon']} {g['group']}</div>
    <div style="overflow-x:auto;"><table>
      <tr><th>Instrument</th><th>Price / Day</th><th>1M</th><th>3M</th><th>1Y</th>
          <th>Trend</th><th>52w&nbsp;pos</th><th style="min-width:280px;">Why now</th></tr>
      {rows}
    </table></div>"""
        return (
            '<div class="section"><div class="section-header">'
            'Cross-Asset Opportunities &mdash; Metals &middot; Commodities &middot; Crypto'
            '</div>'
            f'<div class="section-body">{body}</div></div>'
        )

    def _build_footer(self, date_str: str, time_str: str) -> str:
        return f"""
<div class="report-footer">
  <div class="brand">TRADING AI RESEARCH</div>
  <div style="margin-top:6px;">
    {date_str} | {time_str} SGT | US Market Coverage<br>
    This report is auto-generated using quantitative analysis of publicly available market data.<br>
    Research and technical signals only \u2014 NOT financial or investment advice.<br>
    Past performance does not guarantee future results. All decisions are your own responsibility.
  </div>
</div>

</body>
</html>"""
