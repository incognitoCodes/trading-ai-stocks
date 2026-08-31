#!/usr/bin/env python3
"""
run_holdings_weekly.py — Weekly (Monday) holdings insights email.

Pulls the trader's live US-listed stock/ETF holdings from MooMoo and emails a
"how could my holdings move this fortnight, and why" briefing: for each name,
a dated catalyst timeline (constituent earnings for thematic ETFs, company
earnings/ex-div, and US macro) plus a symmetric bull-vs-bear scenario.

Delivered once a week on Monday morning (SGT) via launchd + run_with_guard.py.

Usage:
  python -m research_agents.run_holdings_weekly            # build + email
  python -m research_agents.run_holdings_weekly --no-email # build only

Read-only w.r.t. trading — it never places orders. Educational event analysis,
NOT financial advice.
"""

import sys
import os
import argparse
import logging
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

_env_file = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(_env_file):
    with open(_env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

from research_agents.holdings_insights import HoldingsInsightsAdvisor
from research_agents.holdings_report import HoldingsReportGenerator
from research_agents.macro_calendar import upcoming_macro_events
from research_agents.email_sender import EmailSender
from research_agents.config import HOLDINGS_EMAIL_RECIPIENT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_holdings_weekly")


def run(send_email: bool = True):
    start = time.time()
    logger.info(f"=== Weekly Holdings Insights — {datetime.now():%Y-%m-%d %H:%M:%S} ===")

    advisor = HoldingsInsightsAdvisor()
    if not advisor.connect():
        logger.error("Could not connect to MooMoo OpenD — is it running? Aborting.")
        return None
    try:
        logger.info("Fetching US-listed holdings + building event scenarios...")
        holdings = advisor.build()
    finally:
        advisor.close()

    logger.info(f"  {len(holdings)} US-listed holding(s): "
                + ", ".join(f"{h['ticker']}(${h.get('market_val',0):,.0f})" for h in holdings))
    for h in holdings:
        n_const = sum(1 for e in h.get("events", []) if e.get("type") == "constituent_earnings")
        logger.info(f"    {h['ticker']}: {len(h.get('events',[]))} catalysts "
                    f"({n_const} constituent earnings), ~2wk swing {h['scenario'].get('expected_move_2w')}")

    logger.info("Generating report...")
    report = HoldingsReportGenerator()
    html = report.generate(holdings, macro_events=upcoming_macro_events(within_days=21))

    # Save a copy
    os.makedirs(os.path.join(PROJECT_ROOT, "reports"), exist_ok=True)
    fpath = os.path.join(PROJECT_ROOT, "reports",
                         f"holdings_insights_{datetime.now():%Y%m%d_%H%M%S}.html")
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"  Saved {fpath}")

    if send_email:
        if not HOLDINGS_EMAIL_RECIPIENT:
            logger.warning("No HOLDINGS_EMAIL_RECIPIENT configured — not emailing.")
        else:
            monday = datetime.now().strftime("%b %d")
            subject = f"Weekly Holdings Insights — Week of {monday}"
            sent = EmailSender().send_report(
                html, subject=subject, recipients=[HOLDINGS_EMAIL_RECIPIENT],
            )
            logger.info(f"  Email {'sent to ' + HOLDINGS_EMAIL_RECIPIENT if sent else 'NOT sent'}")

    logger.info(f"=== Done in {time.time() - start:.1f}s ===")
    return holdings


def main():
    ap = argparse.ArgumentParser(description="Weekly holdings insights")
    ap.add_argument("--no-email", action="store_true", help="Build but do not email")
    args = ap.parse_args()
    run(send_email=not args.no_email)


if __name__ == "__main__":
    main()
