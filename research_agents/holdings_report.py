"""
holdings_report.py — HTML report for daily holdings insights.

Renders one card per US-listed holding: position snapshot, live metrics, a
dated event timeline, and a symmetric bull-vs-bear scenario for the next ~2
weeks. Educational event analysis — NOT financial advice.
"""

import os
from datetime import datetime

try:
    from research_agents.holdings_insights import RESEARCH_ASOF
except Exception:
    RESEARCH_ASOF = ""

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def _pl_color(v):
    return "#00c853" if (v or 0) >= 0 else "#f44336"


def _age(dt):
    """Relative age string from a naive UTC datetime (or '')."""
    if not dt:
        return ""
    delta = datetime.utcnow() - dt
    if delta.days >= 1:
        return f"{delta.days}d ago"
    hrs = delta.seconds // 3600
    if hrs >= 1:
        return f"{hrs}h ago"
    return "just now"


class HoldingsReportGenerator:

    def generate(self, holdings: list, macro_events: list = None) -> str:
        now = datetime.now()
        date_str = now.strftime("%A, %B %d, %Y")
        time_str = now.strftime("%H:%M")
        # Week range: Monday (of the current week) through Friday
        from datetime import timedelta
        monday = now.date() - timedelta(days=now.weekday())
        friday = monday + timedelta(days=4)
        week_of = (f"{monday.strftime('%b %d')} – {friday.strftime('%b %d, %Y')}"
                   if monday.month == friday.month
                   else f"{monday.strftime('%b %d')} – {friday.strftime('%b %d, %Y')}")

        cards = "".join(self._card(h) for h in holdings) or (
            '<div class="section"><p>No US-listed stock/ETF holdings found.</p></div>'
        )
        macro_html = self._macro(macro_events) if macro_events else ""

        return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Weekly Holdings Insights — Week of {week_of}</title>
<style>
  body {{ font-family:'Segoe UI',Tahoma,sans-serif; margin:0; padding:20px; background:#f5f6fa; color:#2c3e50; }}
  .container {{ max-width:1080px; margin:0 auto; }}
  .header {{ background:linear-gradient(135deg,#0f2027,#203a43,#2c5364); color:#fff; padding:28px; border-radius:12px; margin-bottom:18px; }}
  .header h1 {{ margin:0 0 4px; font-size:23px; }}
  .header .sub {{ opacity:.85; font-size:13px; }}
  .disclaimer {{ background:#fff3cd; border:1px solid #ffc107; border-radius:8px; padding:10px 14px; font-size:11.5px; color:#856404; margin-bottom:18px; }}
  .section {{ background:#fff; border-radius:12px; padding:20px; margin-bottom:18px; box-shadow:0 2px 8px rgba(0,0,0,.08); }}
  .section h2 {{ margin-top:0; font-size:17px; border-bottom:2px solid #eee; padding-bottom:8px; }}
  .hcard {{ background:#fff; border-radius:12px; padding:0; margin-bottom:18px; box-shadow:0 2px 8px rgba(0,0,0,.08); overflow:hidden; }}
  .hcard .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; padding:16px 20px; background:linear-gradient(135deg,#1a1a2e,#16213e); color:#fff; flex-wrap:wrap; }}
  .hcard .tkr {{ font-size:20px; font-weight:800; }}
  .hcard .nm {{ font-size:12px; opacity:.8; }}
  .lev-badge {{ background:#e53935; color:#fff; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px; margin-left:8px; vertical-align:middle; }}
  .pos-right {{ text-align:right; font-size:12px; }}
  .metrics {{ display:flex; gap:0; flex-wrap:wrap; border-bottom:1px solid #eee; }}
  .metric {{ flex:1; min-width:96px; padding:10px 14px; border-right:1px solid #f0f0f0; }}
  .metric .l {{ font-size:10px; color:#888; text-transform:uppercase; letter-spacing:.4px; }}
  .metric .v {{ font-size:15px; font-weight:700; margin-top:2px; }}
  .body {{ padding:16px 20px; }}
  .timeline {{ margin:0 0 14px; }}
  .ev {{ display:flex; align-items:baseline; gap:8px; font-size:12.5px; margin:5px 0; }}
  .ev .d {{ font-weight:700; white-space:nowrap; min-width:120px; }}
  .badge {{ padding:1px 6px; border-radius:4px; font-size:9px; font-weight:700; color:#fff; }}
  .b-HIGH {{ background:#e53935; }} .b-MEDIUM {{ background:#ff9800; }} .b-LOW {{ background:#78909c; }}
  .scen {{ display:flex; gap:14px; flex-wrap:wrap; }}
  .col {{ flex:1; min-width:260px; border-radius:8px; padding:12px 14px; }}
  .bull {{ background:#e8f5e9; border:1px solid #a5d6a7; }}
  .bear {{ background:#ffebee; border:1px solid #ef9a9a; }}
  .col h4 {{ margin:0 0 6px; font-size:13.5px; }}
  .bull h4 {{ color:#1b5e20; }} .bear h4 {{ color:#b71c1c; }}
  .col ul {{ margin:6px 0 0; padding-left:18px; font-size:12px; line-height:1.5; }}
  .mag {{ font-size:12px; font-weight:700; }}
  .lev-note {{ background:#fff8e1; border-left:3px solid #f9a825; padding:8px 12px; font-size:11.5px; color:#7a5b00; margin:10px 0 0; border-radius:4px; }}
  .nw {{ font-size:12px; margin:4px 0; line-height:1.35; }}
  .nw-tk {{ display:inline-block; background:#eceff1; color:#37474f; font-weight:700; font-size:9.5px; padding:1px 5px; border-radius:3px; margin-right:6px; vertical-align:middle; }}
  .nw-t {{ color:#1a1a2e; }}
  .nw-src {{ color:#999; font-size:10.5px; margin-left:6px; white-space:nowrap; }}
  .watch {{ font-size:11.5px; color:#555; margin-top:10px; }}
  .footer {{ text-align:center; color:#999; font-size:11px; margin-top:16px; }}
</style></head><body><div class="container">
<div class="header">
  <h1>📊 Weekly Holdings Insights</h1>
  <div class="sub">Week of {week_of} · sent every Monday · US-listed stocks &amp; ETFs · bull-vs-bear scenarios over a ~2-week outlook</div>
</div>
<div class="disclaimer"><strong>Educational event analysis — NOT financial advice.</strong>
  Bull/bear cases are scenario ranges driven by scheduled catalysts, not predictions or buy/sell
  recommendations. Magnitudes are rough, derived from recent realized volatility (ATR).
  Event insights reflect research{(' as of ' + RESEARCH_ASOF) if RESEARCH_ASOF else ''} plus live headlines.</div>
{cards}
{macro_html}
<div class="footer">Trading AI · Holdings Insights · {date_str} {time_str} · scenarios only, not advice.</div>
</div></body></html>"""

    def _card(self, h: dict) -> str:
        s = h.get("scenario", {})
        lev = (h.get("ctx", {}) or {}).get("leverage", 1)
        lev_badge = f'<span class="lev-badge">{lev}× LEVERAGED</span>' if lev >= 2 else ""
        negligible = abs(h.get("market_val", 0)) < 50
        neg = ' <span style="font-size:10px;opacity:.7;">(fractional / negligible)</span>' if negligible else ""

        day = h.get("day_change_pct")
        day_html = (f'<span style="color:{_pl_color(day)}">{day:+.2f}%</span>'
                    if day is not None else "—")
        rng = h.get("range_52w") or {}
        rng_html = (f"${rng.get('low','?')}–${rng.get('high','?')}"
                    + (f" · {rng.get('pos_pct'):.0f}% of range" if rng.get("pos_pct") is not None else "")
                    ) if rng else "—"
        theme = (h.get("ctx", {}) or {}).get("theme") or h.get("sector") or ""

        # event timeline
        evs = ""
        for e in h.get("events", [])[:8]:
            insight = e.get("insight") or e.get("note", "")
            evs += (f'<div class="ev"><span class="d">{e["date"]} '
                    f'<span style="color:#888;">({e["days_away"]}d)</span></span>'
                    f'<span class="badge b-{e.get("impact","LOW")}">{e.get("impact","")}</span>'
                    f'<span><strong>{e["name"]}</strong> — {insight}</span></div>')
        if not evs:
            evs = '<div class="ev" style="color:#888;">No dated catalysts in the next 3 weeks.</div>'

        bull = s.get("bull", {}); bear = s.get("bear", {})
        bull_ul = "".join(f"<li>{d}</li>" for d in bull.get("drivers", []))
        bear_ul = "".join(f"<li>{d}</li>" for d in bear.get("drivers", []))
        lev_note = (f'<div class="lev-note">⚠️ {s["leverage_note"]}</div>'
                    if s.get("leverage_note") else "")

        # Key constituent news (ETFs) / recent news (single stocks)
        news = h.get("news") or []
        news_html = ""
        if news:
            hdr = "📰 Key constituent news" if lev >= 2 else "📰 Recent news"
            rows = ""
            for n in news[:5]:
                meta = " · ".join(x for x in [n.get("publisher", ""), _age(n.get("published"))] if x)
                rows += (f'<div class="nw"><span class="nw-tk">{n.get("about_ticker","")}</span>'
                         f'<span class="nw-t">{n["title"]}</span>'
                         f'<span class="nw-src">— {meta}</span></div>')
            news_html = (
                f'<div style="margin:10px 0 2px;">'
                f'<div style="font-size:11px;color:#888;text-transform:uppercase;'
                f'letter-spacing:.4px;margin-bottom:4px;">{hdr}</div>{rows}</div>')

        return f"""
<div class="hcard">
  <div class="top">
    <div>
      <div class="tkr">{h['ticker']}{lev_badge}</div>
      <div class="nm">{h.get('name','')}{neg}</div>
      <div style="font-size:11px;opacity:.75;margin-top:3px;">{theme}</div>
    </div>
    <div class="pos-right">
      <div>{h['qty']:.4f} sh · mkt ${h.get('market_val',0):,.0f}</div>
      <div>Unrealized: <strong style="color:{_pl_color(h.get('unrealized_pl'))};">
        ${h.get('unrealized_pl',0):,.0f} ({h.get('pl_ratio',0):+.1f}%)</strong></div>
    </div>
  </div>
  <div class="metrics">
    <div class="metric"><div class="l">Price</div><div class="v">${h.get('price',0):,.2f}</div></div>
    <div class="metric"><div class="l">Day</div><div class="v">{day_html}</div></div>
    <div class="metric"><div class="l">Daily ATR</div><div class="v">{(str(h.get('atr_pct'))+'%') if h.get('atr_pct') else '—'}</div></div>
    <div class="metric"><div class="l">~2wk swing</div><div class="v">{s.get('expected_move_2w','—')}</div></div>
    <div class="metric"><div class="l">Trend</div><div class="v" style="font-size:12.5px;">{h.get('trend','—')}</div></div>
    <div class="metric"><div class="l">52-wk range</div><div class="v" style="font-size:11.5px;">{rng_html}</div></div>
  </div>
  <div class="body">
    <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.4px;margin-bottom:5px;">Upcoming catalysts</div>
    <div class="timeline">{evs}</div>
    {news_html}
    <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.4px;margin:10px 0 6px;">
      How it could move · key catalyst: <span style="color:#333;">{s.get('key_catalyst','')}</span></div>
    <div class="scen">
      <div class="col bull">
        <h4>▲ Bull case <span class="mag">{bull.get('magnitude','')}</span></h4>
        <ul>{bull_ul}</ul>
      </div>
      <div class="col bear">
        <h4>▼ Bear case <span class="mag">{bear.get('magnitude','')}</span></h4>
        <ul>{bear_ul}</ul>
      </div>
    </div>
    {lev_note}
  </div>
</div>"""

    def _macro(self, macro_events: list) -> str:
        rows = ""
        for e in macro_events[:7]:
            rows += (f'<div class="ev"><span class="d">{e["date"]} '
                     f'<span style="color:#888;">({e["days_away"]}d)</span></span>'
                     f'<span class="badge b-{e.get("impact","LOW")}">{e.get("impact","")}</span>'
                     f'<span><strong>{e["event"]}</strong> — {e.get("note","")}</span></div>')
        return (f'<div class="section"><h2>🇺🇸 Market-wide catalysts (affect all holdings)</h2>'
                f'<p style="font-size:11.5px;color:#666;margin-top:0;">Your leveraged holdings '
                f'(SOXL, KORU) are especially sensitive to these — they amplify the index reaction.</p>'
                f'{rows}</div>')
