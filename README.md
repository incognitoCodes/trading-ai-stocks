# Trading AI — Stock Research

A daily stock-research pipeline. It pulls market data, runs technical and
fundamental analysis across a configurable universe (S&P 500 / NASDAQ-100 / sector
ETFs), scores opportunities, scans for dips, layers in news sentiment, backtests
signals, and emails an HTML research report.

No broker connection and no order execution — this repository is analysis and
reporting only. The options trading system lives in a separate repository.

## What's inside

| Area | Modules |
|------|---------|
| Pipeline entry point | `research_agents/run_daily.py` |
| Data collection | `data_collector.py`, `watchlist.py` |
| Analysis | `technical_analyzer.py`, `fundamental_screener.py`, `sector_analyzer.py` |
| Opportunity / dip finding | `opportunity_finder.py`, `dip_hunter.py`, `deep_researcher.py` |
| News | `news_sentiment.py` |
| Backtesting | `backtester.py` |
| Reporting / email | `report_generator.py`, `email_sender.py` |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Email settings are read from environment variables (a local `.env` file is loaded
automatically and is git-ignored). Nothing personal is committed. Email is simply
skipped if these are unset, so you can run the pipeline and just read the generated
HTML report under `reports/`.

| Variable | Purpose |
|----------|---------|
| `RESEARCH_EMAIL_SENDER` | Gmail address used to send the report |
| `RESEARCH_EMAIL_PASSWORD` | Gmail **App Password** (not your login password) |
| `RESEARCH_EMAIL_RECIPIENTS` | Comma-separated recipients |

Example `.env`:

```
RESEARCH_EMAIL_SENDER=you@gmail.com
RESEARCH_EMAIL_PASSWORD=your_app_password
RESEARCH_EMAIL_RECIPIENTS=you@gmail.com
```

## Usage

```bash
python -m research_agents.run_daily            # full universe
python -m research_agents.run_daily --quick    # NASDAQ-100+ quick scan
```

Generated reports are written to `reports/` (git-ignored).

## Disclaimer

This is personal software for educational use. It is not investment advice and makes
no guarantee of accuracy. Do your own research before making any investment decision.
