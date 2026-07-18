# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Load the raw CSV, clean it, and add a few derived features.

Apart from load_dataset(), the functions here have no I/O. That makes
them easy to unit test and to reuse at prediction time on a single row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_CSV, FEATURES, NON_PREDICTIVE, POPULAR_THRESHOLD, TARGET


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset(path=None) -> pd.DataFrame:
    """Read the CSV and strip leading whitespace from column names.

    The UCI distribution has a leading space on every column name
    (" n_tokens_title"). Stripping it keeps downstream code readable.
    """
    path = path or DATA_CSV
    df = pd.read_csv(path)
    df = df.rename(columns=lambda c: c.strip())
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-predictive columns, force numeric types, drop bad rows.

    The UCI dataset has a handful of rows where n_tokens_content is zero
    (empty article) and the ratio columns are meaningless. I drop those
    rows. Any value that can't be coerced to a number becomes NaN and is
    then dropped as well.
    """
    df = df.copy()
    # Drop non-predictive columns if present
    for col in NON_PREDICTIVE:
        if col in df.columns:
            df = df.drop(columns=col)

    # Empty-article rows
    if "n_tokens_content" in df.columns:
        df = df[df["n_tokens_content"] > 0].copy()

    # Coerce to numeric; invalid → NaN → drop
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add five derived features on top of the 58 UCI columns.

    Interaction and density features the raw data doesn't encode. The
    original 58 columns are untouched so the API still publishes the
    canonical UCI schema. Models are trained on (canonical + engineered).
    """
    df = df.copy()

    # Link density per word.
    df["hrefs_per_token"] = df["num_hrefs"] / df["n_tokens_content"].clip(lower=1)
    df["self_hrefs_ratio"] = df["num_self_hrefs"] / df["num_hrefs"].clip(lower=1)

    # Media density per word.
    df["media_per_token"] = (df["num_imgs"] + df["num_videos"]) / df[
        "n_tokens_content"
    ].clip(lower=1)

    # Sentiment magnitude, signed-agnostic.
    df["sentiment_magnitude"] = df["global_sentiment_polarity"].abs()

    # Spread of average keyword popularity.
    df["kw_avg_spread"] = df["kw_max_avg"] - df["kw_min_avg"]

    return df


ENGINEERED_FEATURES = [
    "hrefs_per_token",
    "self_hrefs_ratio",
    "media_per_token",
    "sentiment_magnitude",
    "kw_avg_spread",
]

ALL_FEATURES = FEATURES + ENGINEERED_FEATURES


# ---------------------------------------------------------------------------
# Splitting & target derivation
# ---------------------------------------------------------------------------
def make_targets(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (regression target, classification target).

    The raw share count is heavy-tailed (a few articles hit millions of
    shares). Modelling log1p(shares) is the standard fix and gives a much
    better R² than raw shares. The classification target is 1 if shares
    is at least POPULAR_THRESHOLD, else 0.
    """
    y_reg = np.log1p(df[TARGET].astype(float))
    y_cls = (df[TARGET] >= POPULAR_THRESHOLD).astype(int)
    return y_reg, y_cls


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix in canonical column order."""
    return df[ALL_FEATURES].copy()
