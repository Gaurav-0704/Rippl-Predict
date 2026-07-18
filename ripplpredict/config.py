# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Paths, feature list, and model thresholds.

I keep the feature list here instead of reading it from the CSV header so
that training, tests, and the API never disagree on the column order.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_CSV = DATA_DIR / "OnlineNewsPopularity.csv"

MODELS_DIR.mkdir(exist_ok=True, parents=True)
DATA_DIR.mkdir(exist_ok=True, parents=True)

# UCI Online News Popularity feature schema.
# https://archive.ics.uci.edu/dataset/332/online+news+popularity
# The raw file has two non-predictive columns, `url` and `timedelta`, that
# I drop during cleaning. The target is `shares` (integer share count).

NON_PREDICTIVE = ["url", "timedelta"]
TARGET = "shares"

# 58 predictive numeric features, in the canonical UCI order.
FEATURES: list[str] = [
    # Article token/structure features
    "n_tokens_title",
    "n_tokens_content",
    "n_unique_tokens",
    "n_non_stop_words",
    "n_non_stop_unique_tokens",
    "num_hrefs",
    "num_self_hrefs",
    "num_imgs",
    "num_videos",
    "average_token_length",
    "num_keywords",
    # Data channel one-hots
    "data_channel_is_lifestyle",
    "data_channel_is_entertainment",
    "data_channel_is_bus",
    "data_channel_is_socmed",
    "data_channel_is_tech",
    "data_channel_is_world",
    # Keyword statistics
    "kw_min_min",
    "kw_max_min",
    "kw_avg_min",
    "kw_min_max",
    "kw_max_max",
    "kw_avg_max",
    "kw_min_avg",
    "kw_max_avg",
    "kw_avg_avg",
    # Self-reference (Mashable links)
    "self_reference_min_shares",
    "self_reference_max_shares",
    "self_reference_avg_sharess",
    # Day-of-week one-hots
    "weekday_is_monday",
    "weekday_is_tuesday",
    "weekday_is_wednesday",
    "weekday_is_thursday",
    "weekday_is_friday",
    "weekday_is_saturday",
    "weekday_is_sunday",
    "is_weekend",
    # LDA topic distributions (5 topics)
    "LDA_00",
    "LDA_01",
    "LDA_02",
    "LDA_03",
    "LDA_04",
    # NLP sentiment / subjectivity
    "global_subjectivity",
    "global_sentiment_polarity",
    "global_rate_positive_words",
    "global_rate_negative_words",
    "rate_positive_words",
    "rate_negative_words",
    "avg_positive_polarity",
    "min_positive_polarity",
    "max_positive_polarity",
    "avg_negative_polarity",
    "min_negative_polarity",
    "max_negative_polarity",
    "title_subjectivity",
    "title_sentiment_polarity",
    "abs_title_subjectivity",
    "abs_title_sentiment_polarity",
]

# Binary classification threshold. An article counts as "popular" if its
# share count is at least 1400. This is the median in the UCI paper
# (Fernandes, Vinagre & Cortez, 2015) and is what most baselines use.
POPULAR_THRESHOLD = 1400

# Model artefact paths
MODEL_REG_PATH = MODELS_DIR / "regressor.joblib"
MODEL_CLS_PATH = MODELS_DIR / "classifier.joblib"
FEATURE_STATS_PATH = MODELS_DIR / "feature_stats.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

assert len(FEATURES) == 58, f"Expected 58 features, got {len(FEATURES)}"
