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

## Backtesting

```bash
python -m research_agents.run_backtest                      # default 12-name basket, 2y
python -m research_agents.run_backtest --period 4y --top-k 4
python -m research_agents.run_backtest --tickers AAPL MSFT NVDA SPY
python -m research_agents.run_daily --backtest              # attach to the daily run
```

Two strategies are implemented, both validated on a 12-megacap basket
(SPY, QQQ, AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, JPM, XOM, UNH)
over Jul 2022 – Jul 2026 with an in-sample / out-of-sample split and
0.05%/side transaction costs:

**Signal timing (v2)** — enter on `BUY`/`STRONG_BUY`, exit only on
`STRONG_SELL`. The original v1 (exit on any `SELL`) gave up ~24pp per 2y
window to buy-and-hold because "overbought" kept firing during uptrends.
v2 roughly matches buy-and-hold with slightly lower drawdown. Trend
filters (SMA200 gate) and ATR trailing stops were tested and made results
*worse* in both sample windows, so they were rejected.

**Relative-strength portfolio** — hold the top-4 names ranked by the
*inverse* of the composite score, rebalanced monthly. Validation found the
composite score is inversely predictive cross-sectionally (the "oversold"
names it favors keep losing; the "overbought" names keep winning):

| Window | Strength top-4 | Equal-weight benchmark |
|---|---|---|
| In-sample (Jul 22 – Jul 24) | +87.1% (Sharpe 2.90) | +72.4% (Sharpe 3.12) |
| Out-of-sample (Jul 24 – Jul 26) | +88.9% (Sharpe 1.40) | +48.2% (Sharpe 1.09) |
| Most recent 14 months only | +31.0% | +43.7% |

The edge is period-dependent (strong Jul 2024 – mid 2025, cold after) —
that's the nature of momentum. Weekly rebalancing destroys it; monthly is
load-bearing.

**Honest caveats:** 12 tickers, 4 years, megacap-only universe,
survivorship-biased by construction. No timing variant beat buy-and-hold
on raw return over the full period. Treat all of this as signal research,
not a money machine.

## Disclaimer

This is personal software for educational use. It is not investment advice and makes
no guarantee of accuracy. Do your own research before making any investment decision.
