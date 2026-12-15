# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Fetch an article URL and compute the UCI features we can from raw HTML.

Computable from the page alone:
  n_tokens_title, n_tokens_content,
  n_unique_tokens, n_non_stop_words, n_non_stop_unique_tokens,
  num_hrefs, num_self_hrefs, num_imgs, num_videos,
  average_token_length, num_keywords (from meta keywords),
  data_channel_is_* (guessed from the URL path),
  weekday_is_*, is_weekend (from the article's publish date, when present),
  global_subjectivity, global_sentiment_polarity (VADER),
  global_rate_positive_words, global_rate_negative_words,
  rate_positive_words, rate_negative_words,
  avg/min/max positive & negative polarity (per-sentence VADER),
  title_subjectivity, title_sentiment_polarity, and their abs variants.

Not computable without Mashable's private data, so defaulted to training
means:
  kw_min_min ... kw_avg_avg       (keyword popularity stats),
  self_reference_*_shares         (Mashable self-link history),
  LDA_00 ... LDA_04                (topic distribution over the corpus).

The returned feature dict is merged by the /predict/url endpoint with the
training-set means for anything missing, exactly the same way /predict works.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .safe_fetch import safe_get

# Small English stopword set. Inline instead of pulling in nltk data.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "this", "that", "these", "those", "its", "their", "our",
    "your", "his", "as",
}

# Map URL path fragments → data_channel one-hot
CHANNEL_KEYWORDS = {
    "data_channel_is_lifestyle": ("lifestyle", "living", "style", "health"),
    "data_channel_is_entertainment": ("entertainment", "watercooler", "film", "music", "tv"),
    "data_channel_is_bus": ("business", "finance", "markets"),
    "data_channel_is_socmed": ("social", "social-media", "socmed"),
    "data_channel_is_tech": ("tech", "technology", "gadgets", "dev"),
    "data_channel_is_world": ("world", "politics", "us"),
}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0 Safari/537.36"
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _channel_flags(url: str) -> dict[str, int]:
    path = urlparse(url).path.lower()
    out = {key: 0 for key in CHANNEL_KEYWORDS}
    for key, hints in CHANNEL_KEYWORDS.items():
        if any(h in path for h in hints):
            out[key] = 1
            return out  # mutually exclusive channels
    return out


def _weekday_flags(publish_date: datetime | None) -> dict[str, int]:
    days = [
        "weekday_is_monday", "weekday_is_tuesday", "weekday_is_wednesday",
        "weekday_is_thursday", "weekday_is_friday", "weekday_is_saturday",
        "weekday_is_sunday",
    ]
    flags = {d: 0 for d in days}
    if publish_date is None:
        # Fall back to today
        publish_date = datetime.now(ZoneInfo("UTC"))
    flags[days[publish_date.weekday()]] = 1
    flags["is_weekend"] = int(publish_date.weekday() >= 5)
    return flags


def _parse_publish_date(soup: BeautifulSoup) -> datetime | None:
    # Try common meta tags
    for attrs in (
        {"property": "article:published_time"},
        {"name": "pubdate"},
        {"name": "publish-date"},
        {"itemprop": "datePublished"},
    ):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            try:
                return datetime.fromisoformat(tag["content"].replace("Z", "+00:00"))
            except ValueError:
                continue
    t = soup.find("time")
    if t and t.get("datetime"):
        try:
            return datetime.fromisoformat(t["datetime"].replace("Z", "+00:00"))
        except ValueError:
            pass
    return None


def _polarity_stats(analyzer: SentimentIntensityAnalyzer, sentences: list[str]) -> dict[str, float]:
    """Per-sentence VADER polarities split into positive / negative pools."""
    if not sentences:
        return {
            "avg_positive_polarity": 0.0,
            "min_positive_polarity": 0.0,
            "max_positive_polarity": 0.0,
            "avg_negative_polarity": 0.0,
            "min_negative_polarity": 0.0,
            "max_negative_polarity": 0.0,
        }

    pos_scores, neg_scores = [], []
    for s in sentences:
        vs = analyzer.polarity_scores(s)
        if vs["compound"] > 0:
            pos_scores.append(vs["compound"])
        elif vs["compound"] < 0:
            neg_scores.append(abs(vs["compound"]))

    def _agg(scores: list[float], sign: int) -> tuple[float, float, float]:
        if not scores:
            return 0.0, 0.0, 0.0
        avg = sum(scores) / len(scores)
        return avg * sign, min(scores) * sign, max(scores) * sign

    avg_p, min_p, max_p = _agg(pos_scores, +1)
    avg_n, min_n, max_n = _agg(neg_scores, -1)
    return {
        "avg_positive_polarity": round(avg_p, 4),
        "min_positive_polarity": round(min_p, 4),
        "max_positive_polarity": round(max_p, 4),
        "avg_negative_polarity": round(avg_n, 4),
        "min_negative_polarity": round(min_n, 4),
        "max_negative_polarity": round(max_n, 4),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def extract_features(url: str) -> tuple[dict[str, float], dict[str, str]]:
    """Fetch ``url`` and return (features_dict, metadata_dict).

    The features dict contains only fields we could compute from the page;
    the caller fills the rest from training-set means. The metadata dict has
    human-readable info about what was extracted, for the UI.
    """
    # SSRF-safe fetch: public IPs only, pinned connection, re-validated
    # redirects, size and time limits. See ripplpredict/safe_fetch.py.
    _final_url, body, _ctype = safe_get(url, user_agent=_USER_AGENT)
    soup = BeautifulSoup(body, "lxml")

    # --- Title & body text -------------------------------------------------
    title = (soup.title.text if soup.title else "").strip()
    for bad in soup(["script", "style", "nav", "footer", "aside", "header"]):
        bad.decompose()

    # Try <article> first, then <main>, then fall back to <body>.
    root = soup.find("article") or soup.find("main") or soup.body or soup
    body_text = root.get_text(separator=" ", strip=True)

    title_tokens = _tokenize(title)
    body_tokens = _tokenize(body_text)

    if not body_tokens:
        raise ValueError("No article body could be extracted from that URL.")

    unique = set(body_tokens)
    non_stop = [t for t in body_tokens if t not in STOPWORDS]
    non_stop_unique = set(non_stop)

    features: dict[str, float] = {
        "n_tokens_title": len(title_tokens),
        "n_tokens_content": len(body_tokens),
        "n_unique_tokens": round(len(unique) / max(1, len(body_tokens)), 6),
        "n_non_stop_words": round(len(non_stop) / max(1, len(body_tokens)), 6),
        "n_non_stop_unique_tokens": round(
            len(non_stop_unique) / max(1, len(non_stop)), 6
        ),
        "average_token_length": round(
            sum(len(t) for t in body_tokens) / max(1, len(body_tokens)), 4
        ),
    }

    # --- Links / media -----------------------------------------------------
    domain = urlparse(url).netloc
    all_hrefs = root.find_all("a", href=True)
    self_hrefs = [a for a in all_hrefs if domain in (a["href"] or "")]
    features["num_hrefs"] = len(all_hrefs)
    features["num_self_hrefs"] = len(self_hrefs)
    features["num_imgs"] = len(root.find_all("img"))
    features["num_videos"] = len(root.find_all(["video", "iframe"]))

    # --- Keywords ----------------------------------------------------------
    kw_tag = soup.find("meta", attrs={"name": "keywords"})
    if kw_tag and kw_tag.get("content"):
        keywords = [k.strip() for k in kw_tag["content"].split(",") if k.strip()]
    else:
        # Fallback: top 10 most-common non-stopwords
        counts = Counter(non_stop)
        keywords = [w for w, _ in counts.most_common(10)]
    features["num_keywords"] = min(10, max(1, len(keywords)))

    # --- Channel & weekday -------------------------------------------------
    features.update(_channel_flags(url))
    features.update(_weekday_flags(_parse_publish_date(soup)))

    # --- Sentiment ---------------------------------------------------------
    analyzer = SentimentIntensityAnalyzer()
    body_scores = analyzer.polarity_scores(body_text[:5000])  # cap for speed
    title_scores = analyzer.polarity_scores(title)

    pos_rate = body_scores["pos"]
    neg_rate = body_scores["neg"]
    features.update(
        {
            "global_subjectivity": round(body_scores["pos"] + body_scores["neg"], 4),
            "global_sentiment_polarity": round(body_scores["compound"], 4),
            "global_rate_positive_words": round(pos_rate, 4),
            "global_rate_negative_words": round(neg_rate, 4),
            "rate_positive_words": round(
                pos_rate / max(1e-6, pos_rate + neg_rate), 4
            ),
            "rate_negative_words": round(
                neg_rate / max(1e-6, pos_rate + neg_rate), 4
            ),
            "title_subjectivity": round(
                title_scores["pos"] + title_scores["neg"], 4
            ),
            "title_sentiment_polarity": round(title_scores["compound"], 4),
            "abs_title_subjectivity": round(
                abs((title_scores["pos"] + title_scores["neg"]) - 0.5), 4
            ),
            "abs_title_sentiment_polarity": round(abs(title_scores["compound"]), 4),
        }
    )

    # Per-sentence polarity stats
    sentences = re.split(r"(?<=[.!?])\s+", body_text)
    features.update(_polarity_stats(analyzer, sentences[:50]))

    metadata = {
        "url": url,
        "title": title[:200],
        "word_count": str(len(body_tokens)),
        "keywords": ", ".join(keywords[:8]),
    }
    return features, metadata
