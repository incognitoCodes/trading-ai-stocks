#!/usr/bin/env python3
"""
run_daily.py — Main Orchestrator for Daily Research.

Run this script daily (manually or via cron) to:
  1. Collect market data for all watchlist tickers
  2. Run technical analysis and generate buy/sell/hold signals
  3. Score fundamentals and rank stocks
  4. Aggregate news and sentiment
  5. Analyze sector performance and rotation
  6. Generate an HTML report
  7. Email the report (if configured)
  8. Optionally run backtesting

Usage:
  python -m research_agents.run_daily               # Full run with default watchlist
  python -m research_agents.run_daily --quick        # Quick scan (top ~22 tickers)
  python -m research_agents.run_daily --backtest     # Include backtesting
  python -m research_agents.run_daily --no-email     # Skip email, just save report
  python -m research_agents.run_daily --tickers AAPL MSFT NVDA  # Custom tickers

Cron example (run at 5pm SGT / 5am ET every weekday):
  0 17 * * 1-5 cd /path/to/Trading_AI && python -m research_agents.run_daily
"""

import sys
import os
import argparse
import logging
import time
from datetime import datetime

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Load .env
_env_file = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(_env_file):
    with open(_env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

from research_agents.data_collector import DataCollector
from research_agents.technical_analyzer import TechnicalAnalyzer
from research_agents.fundamental_screener import FundamentalScreener
from research_agents.news_sentiment import NewsSentiment
from research_agents.sector_analyzer import SectorAnalyzer
from research_agents.report_generator import ReportGenerator
from research_agents.email_sender import EmailSender
from research_agents.backtester import Backtester
from research_agents.opportunity_finder import OpportunityFinder
from research_agents.dip_hunter import DipHunter
from research_agents.deep_researcher import DeepResearcher
from research_agents.watchlist import DEFAULT_WATCHLIST, QUICK_SCAN

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_daily")


def run(
    tickers: list[str] = None,
    quick: bool = False,
    do_backtest: bool = False,
    send_email: bool = True,
):
    """Main daily research pipeline."""
    start_time = time.time()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(f"=== Daily Research Run — {date_str} ===")

    # Select tickers
    if tickers:
        watchlist = tickers
    elif quick:
        watchlist = QUICK_SCAN
    else:
        watchlist = DEFAULT_WATCHLIST

    logger.info(f"Analyzing {len(watchlist)} tickers: {', '.join(watchlist[:10])}{'...' if len(watchlist) > 10 else ''}")

    # Initialize agents
    collector = DataCollector()
    tech_analyzer = TechnicalAnalyzer()
    fund_screener = FundamentalScreener()
    news_agent = NewsSentiment()
    sector_agent = SectorAnalyzer()
    opp_finder = OpportunityFinder()
    dip_hunter = DipHunter()
    deep_researcher = DeepResearcher()
    report_gen = ReportGenerator()
    emailer = EmailSender()

    # Step 1: Market Overview
    logger.info("Step 1/9: Fetching market overview...")
    market_summary = collector.get_market_summary()
    logger.info(f"  Got {len(market_summary)} market indicators")

    # Step 2: Price Data + Technical Analysis
    logger.info("Step 2/9: Fetching price data & running technical analysis...")
    price_data = collector.get_batch_data(watchlist)
    technical_results = []
    for ticker in watchlist:
        df = price_data.get(ticker)
        if df is not None:
            result = tech_analyzer.analyze(ticker, df)
            if result:
                technical_results.append(result)
    logger.info(f"  Analyzed {len(technical_results)} tickers technically")

    # Count signals
    buy_count = sum(1 for t in technical_results if t["signal"] in ("BUY", "STRONG_BUY"))
    sell_count = sum(1 for t in technical_results if t["signal"] in ("SELL", "STRONG_SELL"))
    hold_count = sum(1 for t in technical_results if t["signal"] == "HOLD")
    logger.info(f"  Signals: {buy_count} BUY | {hold_count} HOLD | {sell_count} SELL")

    # Step 3: Fundamental Screening
    logger.info("Step 3/9: Running fundamental analysis...")
    fundamentals_raw = collector.get_batch_fundamentals(watchlist)
    fundamental_results = []
    for ticker in watchlist:
        fund = fundamentals_raw.get(ticker)
        if fund:
            scored = fund_screener.score(fund)
            if scored:
                fundamental_results.append(scored)
    logger.info(f"  Scored {len(fundamental_results)} tickers on fundamentals")

    # Step 4: News & Sentiment
    logger.info("Step 4/9: Aggregating news & sentiment...")
    # Only fetch news for tickers with buy/sell signals + top fundamentals
    signal_tickers = [
        t["ticker"]
        for t in technical_results
        if t["signal"] in ("BUY", "STRONG_BUY", "SELL", "STRONG_SELL")
    ]
    top_fund = [f["ticker"] for f in fund_screener.get_top_fundamentals(fundamental_results, 10)]
    news_tickers = list(set(signal_tickers + top_fund))[:30]  # Cap at 30
    news_data = news_agent.get_batch_news(news_tickers)
    logger.info(f"  Fetched news for {len(news_data)} tickers")

    # Step 5: Sector Analysis
    logger.info("Step 5/9: Analyzing sectors...")
    sector_data = sector_agent.analyze_sectors()
    rotation_signals = sector_agent.get_rotation_signals()
    logger.info(f"  Analyzed {len(sector_data)} sectors")

    # Step 6: Multi-Bagger Opportunity Scan
    logger.info("Step 6/9: Scanning for multi-bagger opportunities (demand catalysts)...")
    opportunities = opp_finder.analyze_opportunities(technical_results, fundamental_results)
    theme_summaries = opp_finder.get_theme_summary()
    top_opps = opp_finder.get_top_opportunities(opportunities, n=15)
    logger.info(f"  Found {len(opportunities)} opportunity stocks across {len(theme_summaries)} themes")
    if top_opps:
        logger.info(f"  Top opportunity: {top_opps[0]['ticker']} (score {top_opps[0]['opportunity_score']}/100)")

    # Step 7: Blue-Chip Dip Hunter
    logger.info("Step 7/9: Running blue-chip dip hunter (buy-the-dip on macro drops)...")
    dip_buys = dip_hunter.find_dip_buys(technical_results, fundamental_results, market_summary)
    dip_sells = dip_hunter.find_sell_signals(technical_results, fundamental_results)
    # A stock can't be both a dip buy AND a sell — if fundamentals are
    # deteriorating (sell), remove it from the dip buy list
    sell_tickers = {d["ticker"] for d in dip_sells}
    dip_buys = [d for d in dip_buys if d["ticker"] not in sell_tickers]
    logger.info(f"  Found {len(dip_buys)} dip-buy opportunities, {len(dip_sells)} sell/avoid signals")
    if dip_buys:
        logger.info(f"  Top dip buy: {dip_buys[0]['ticker']} (score {dip_buys[0]['dip_score']}/100)")

    # Step 8: Deep Research on top candidates
    logger.info("Step 8/9: Running institutional deep research on top picks...")
    # Collect top candidates — dip buys + top opportunities (unique tickers)
    deep_tickers = []
    seen_deep = set()
    for d in dip_buys[:10]:
        t = d["ticker"]
        if t not in seen_deep:
            deep_tickers.append(t)
            seen_deep.add(t)
    for o in top_opps[:10]:
        t = o["ticker"]
        if t not in seen_deep:
            deep_tickers.append(t)
            seen_deep.add(t)
    # Cap at 20 to keep runtime reasonable
    deep_tickers = deep_tickers[:20]
    if deep_tickers:
        deep_research = deep_researcher.research_batch(deep_tickers)
        succeeded = sum(1 for v in deep_research.values() if "error" not in v)
        logger.info(f"  Deep research completed: {succeeded}/{len(deep_tickers)} stocks")
    else:
        deep_research = {}
        logger.info("  No candidates for deep research")

    # Step 8.5: Backtest top signal tickers (before the report so the
    # summary can be included in the email)
    backtest_summary = None
    if do_backtest:
        logger.info("Running backtests on top signal tickers...")
        backtester = Backtester()
        bt_tickers = signal_tickers[:10]
        bt_data = {
            t: price_data[t]
            for t in bt_tickers
            if t in price_data and price_data[t] is not None
        }
        if bt_data:
            bt_results = backtester.backtest_batch(bt_data)
            if bt_results:
                backtest_summary = backtester.format_backtest_summary(bt_results)
                logger.info(f"\n{backtest_summary}")

    # Step 8b: Cross-asset opportunities (gold / silver / commodities / crypto)
    alt_opps = None
    try:
        from research_agents.alt_opportunities import AltOpportunities
        logger.info("Step 8b: Scanning cross-asset opportunities (metals/commodities/crypto)...")
        alt_opps = AltOpportunities().build()
        logger.info(f"  {sum(len(g['instruments']) for g in alt_opps)} instruments across "
                    f"{len(alt_opps)} groups")
    except Exception as e:
        logger.warning(f"  Cross-asset opportunities skipped: {e}")

    # Step 9: Generate Report
    logger.info("Step 9/9: Generating report...")
    html = report_gen.generate(
        market_summary=market_summary,
        technical_results=technical_results,
        fundamental_results=fundamental_results,
        sector_data=sector_data,
        rotation_signals=rotation_signals,
        news_data=news_data,
        opportunities=top_opps,
        theme_summaries=theme_summaries,
        dip_buys=dip_buys,
        dip_sells=dip_sells,
        deep_research=deep_research,
        backtest_summary=backtest_summary,
        alt_opportunities=alt_opps,
    )
    logger.info("  Report generated")

    # Email
    if send_email:
        logger.info("Sending email...")
        sent = emailer.send_report(html)
        if sent:
            logger.info("  Email sent successfully!")
        else:
            logger.warning(
                "  Email not sent. Set RESEARCH_EMAIL_PASSWORD in .env "
                "to enable email delivery."
            )

    elapsed = time.time() - start_time
    logger.info(f"=== Complete in {elapsed:.1f}s ===")

    # ─── Console Output ─────────────────────────────────────────────────

    # 1. Blue-Chip Dip Buys (TOP PRIORITY)
    print("\n" + "=" * 80)
    print("🎯 BUY THE DIP — Blue-Chip Stocks on Macro-Driven Discounts")
    print("=" * 80)
    if dip_buys:
        for d in dip_buys[:10]:
            price_str = f"${d['current_price']:,.2f}" if d.get('current_price') else "N/A"
            print(
                f"\n  {d['ticker']:<8} {price_str:>10}  "
                f"Dip Score: {d['dip_score']}/100  "
                f"Fund: {d['fund_quality']} ({d['fund_score']}/100)  "
                f"RSI: {d.get('rsi', 'N/A'):.0f}"
            )
            print(
                f"           1W: {d['return_1w']:+.1f}%  "
                f"1M: {d['return_1m']:+.1f}%  "
                f"From 52W High: {d['pct_from_52w_high']:+.1f}%"
            )
            for insight in d.get("insights", [])[:3]:
                print(f"    ✅ {insight}")
            for risk in d.get("risk_factors", [])[:1]:
                print(f"    ⚠️  {risk}")
    else:
        print("  No blue-chip dip opportunities detected today.")
        print("  (Market may be stable — no macro-driven drops on quality stocks)")

    # 2. Blue-Chip Sell/Avoid Signals
    if dip_sells:
        print("\n" + "-" * 80)
        print("🚨 SELL / AVOID — Blue-Chips with Deteriorating Fundamentals")
        print("-" * 80)
        for d in dip_sells[:5]:
            price_str = f"${d['current_price']:,.2f}" if d.get('current_price') else "N/A"
            print(
                f"\n  {d['ticker']:<8} {price_str:>10}  "
                f"Sell Score: {d['sell_score']}/100  "
                f"Fund: {d['fund_quality']}"
            )
            for insight in d.get("insights", [])[:3]:
                print(f"    ❌ {insight}")

    # 3. Multi-bagger opportunities
    if top_opps:
        print("\n" + "=" * 80)
        print("🚀 MULTI-BAGGER OPPORTUNITIES — Demand Catalysts (2x-3x Potential)")
        print("=" * 80)
        for opp in top_opps[:10]:
            price_str = f"${opp['current_price']:,.2f}" if opp.get('current_price') else "N/A"
            ret_1y = opp.get("return_1y")
            ret_str = f"1Y: {ret_1y:+.0f}%" if ret_1y is not None else ""
            print(f"\n  {opp['ticker']:<6} {price_str:>10}  Score: {opp['opportunity_score']}/100  [{opp['theme']}]  {ret_str}")
            print(f"    Thesis: {opp['thesis']}")
            for sig in opp.get("multibagger_signals", [])[:2]:
                print(f"    + {sig}")
            for risk in opp.get("risk_factors", [])[:1]:
                print(f"    - Risk: {risk}")

    print("\n" + "=" * 80)
    print("DISCLAIMER: Research signals only — NOT financial advice.\n")

    return technical_results, fundamental_results


def main():
    parser = argparse.ArgumentParser(description="Daily Stock Research Agent")
    parser.add_argument("--quick", action="store_true", help="Quick scan (NASDAQ-100+ top tickers)")
    parser.add_argument("--backtest", action="store_true", help="Include backtesting")
    parser.add_argument("--no-email", action="store_true", help="Skip email delivery")
    parser.add_argument("--tickers", nargs="+", help="Custom ticker list")
    args = parser.parse_args()

    run(
        tickers=args.tickers,
        quick=args.quick,
        do_backtest=args.backtest,
        send_email=not args.no_email,
    )


if __name__ == "__main__":
    main()
