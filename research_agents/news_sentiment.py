"""
news_sentiment.py — News Aggregation & Sentiment Agent.

Collects recent financial news for tickers using:
  - Yahoo Finance RSS feeds
  - yfinance news API
  - Basic keyword-based sentiment scoring

Sentiment is scored from -1.0 (very negative) to +1.0 (very positive).
"""

import logging
import time
import re
from datetime import datetime
from typing import Optional

import feedparser
import yfinance as yf

from research_agents.config import (
    NEWS_SOURCES_RSS,
    MAX_NEWS_PER_TICKER,
    API_DELAY_SECONDS,
)

logger = logging.getLogger(__name__)

# Sentiment keyword dictionaries
POSITIVE_WORDS = {
    "surge", "surges", "surging", "soar", "soars", "soaring",
    "rally", "rallies", "rallying", "jump", "jumps", "jumping",
    "gain", "gains", "gaining", "rise", "rises", "rising",
    "beat", "beats", "beating", "exceed", "exceeds", "exceeding",
    "upgrade", "upgrades", "upgraded", "outperform", "outperforms",
    "bullish", "breakout", "breakthrough", "record", "high",
    "growth", "growing", "profit", "profitable", "strong",
    "buy", "overweight", "optimistic", "positive", "boom",
    "upside", "momentum", "accelerate", "accelerating",
    "dividend", "buyback", "innovation", "launch", "expand",
    "expanding", "recovery", "recover", "rebounds", "rebound",
}

NEGATIVE_WORDS = {
    "crash", "crashes", "crashing", "plunge", "plunges", "plunging",
    "drop", "drops", "dropping", "fall", "falls", "falling",
    "decline", "declines", "declining", "sink", "sinks", "sinking",
    "miss", "misses", "missing", "disappoint", "disappoints",
    "downgrade", "downgrades", "downgraded", "underperform",
    "bearish", "breakdown", "selloff", "sell-off", "low",
    "loss", "losses", "losing", "weak", "weakening",
    "sell", "underweight", "pessimistic", "negative", "bust",
    "downside", "decelerate", "decelerating", "recession",
    "layoff", "layoffs", "lawsuit", "investigation", "fraud",
    "warning", "risk", "debt", "default", "bankruptcy",
    "tariff", "tariffs", "sanction", "sanctions", "inflation",
}

STRONG_POSITIVE = {"surge", "soar", "breakout", "record", "beat", "upgrade"}
STRONG_NEGATIVE = {"crash", "plunge", "bankruptcy", "fraud", "selloff", "downgrade"}


class NewsSentiment:
    """Aggregates news and computes sentiment for stocks."""

    def get_news_for_ticker(self, ticker: str) -> list[dict]:
        """Fetch recent news for a single ticker from multiple sources."""
        all_news = []

        # Source 1: yfinance news
        try:
            stock = yf.Ticker(ticker)
            yf_news = stock.news or []
            for item in yf_news[:MAX_NEWS_PER_TICKER]:
                title = item.get("title", "")
                publisher = item.get("publisher", "")
                link = item.get("link", "")
                pub_date = ""
                if "providerPublishTime" in item:
                    pub_date = datetime.fromtimestamp(
                        item["providerPublishTime"]
                    ).strftime("%Y-%m-%d %H:%M")

                sentiment = self._score_text(title)
                all_news.append({
                    "ticker": ticker,
                    "title": title,
                    "source": publisher,
                    "url": link,
                    "date": pub_date,
                    "sentiment_score": sentiment,
                    "sentiment_label": self._label(sentiment),
                })
        except Exception as e:
            logger.debug(f"yfinance news error for {ticker}: {e}")

        # Source 2: Yahoo Finance RSS
        for rss_template in NEWS_SOURCES_RSS:
            try:
                url = rss_template.format(ticker=ticker)
                feed = feedparser.parse(url)
                for entry in feed.entries[:MAX_NEWS_PER_TICKER]:
                    title = entry.get("title", "")
                    link = entry.get("link", "")
                    pub_date = entry.get("published", "")

                    sentiment = self._score_text(title)
                    all_news.append({
                        "ticker": ticker,
                        "title": title,
                        "source": "Yahoo Finance",
                        "url": link,
                        "date": pub_date,
                        "sentiment_score": sentiment,
                        "sentiment_label": self._label(sentiment),
                    })
            except Exception as e:
                logger.debug(f"RSS error for {ticker}: {e}")

        # Deduplicate by title
        seen = set()
        unique = []
        for item in all_news:
            key = item["title"].lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(item)

        return unique[:MAX_NEWS_PER_TICKER * 2]

    def get_batch_news(self, tickers: list[str]) -> dict[str, list[dict]]:
        """Fetch news for multiple tickers."""
        results = {}
        for ticker in tickers:
            results[ticker] = self.get_news_for_ticker(ticker)
            time.sleep(API_DELAY_SECONDS)
        return results

    def get_ticker_sentiment(self, ticker: str) -> dict:
        """Get aggregate sentiment summary for a ticker."""
        news_items = self.get_news_for_ticker(ticker)
        if not news_items:
            return {
                "ticker": ticker,
                "avg_sentiment": 0.0,
                "sentiment_label": "NEUTRAL",
                "num_articles": 0,
                "positive_count": 0,
                "negative_count": 0,
                "neutral_count": 0,
                "top_headlines": [],
            }

        scores = [n["sentiment_score"] for n in news_items]
        avg = sum(scores) / len(scores)

        return {
            "ticker": ticker,
            "avg_sentiment": round(avg, 3),
            "sentiment_label": self._label(avg),
            "num_articles": len(news_items),
            "positive_count": sum(1 for s in scores if s > 0.1),
            "negative_count": sum(1 for s in scores if s < -0.1),
            "neutral_count": sum(1 for s in scores if -0.1 <= s <= 0.1),
            "top_headlines": [n["title"] for n in sorted(
                news_items, key=lambda x: abs(x["sentiment_score"]), reverse=True
            )[:3]],
        }

    def _score_text(self, text: str) -> float:
        """Score text sentiment using keyword matching. Range: -1.0 to 1.0."""
        if not text:
            return 0.0

        words = set(re.findall(r'\b\w+\b', text.lower()))

        pos_count = len(words & POSITIVE_WORDS)
        neg_count = len(words & NEGATIVE_WORDS)
        strong_pos = len(words & STRONG_POSITIVE)
        strong_neg = len(words & STRONG_NEGATIVE)

        # Weight strong signals more
        raw = (pos_count + strong_pos * 0.5) - (neg_count + strong_neg * 0.5)

        # Normalize to -1..1
        total = pos_count + neg_count + 1  # +1 to avoid division by zero
        score = raw / total

        return max(-1.0, min(1.0, round(score, 3)))

    @staticmethod
    def _label(score: float) -> str:
        if score > 0.3:
            return "VERY_POSITIVE"
        if score > 0.1:
            return "POSITIVE"
        if score < -0.3:
            return "VERY_NEGATIVE"
        if score < -0.1:
            return "NEGATIVE"
        return "NEUTRAL"
