# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Fallback dataset with the exact UCI column layout.

I use this when the real UCI file can't be downloaded, e.g. in CI runs
that have no outbound network. The correlations are toy, so a model
trained on this won't match the numbers in the UCI paper. It is only
meant to keep the training and serving pipeline exercisable end-to-end.

To get the real data, run `python -m ripplpredict.download_data`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES, TARGET


def _one_hot_row(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return an (n, k) matrix where each row is a one-hot vector."""
    out = np.zeros((n, k), dtype=int)
    idx = rng.integers(0, k, size=n)
    out[np.arange(n), idx] = 1
    return out


def generate(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n_rows`` synthetic UCI-schema records."""
    rng = np.random.default_rng(seed)
    n = n_rows

    n_tokens_title = rng.integers(4, 20, n)
    n_tokens_content = rng.integers(50, 4000, n).astype(float)
    n_unique_tokens = np.clip(rng.beta(5, 2, n), 0, 1)
    n_non_stop_words = np.clip(rng.beta(50, 2, n), 0, 1)
    n_non_stop_unique_tokens = np.clip(n_unique_tokens * rng.uniform(0.7, 1.0, n), 0, 1)

    num_hrefs = rng.poisson(10, n)
    num_self_hrefs = rng.poisson(3, n).clip(0, num_hrefs)
    num_imgs = rng.poisson(4, n)
    num_videos = rng.poisson(1, n)
    average_token_length = rng.normal(4.5, 0.5, n).clip(1, 10)
    num_keywords = rng.integers(1, 11, n)

    # Data channel one-hots (6 channels; many articles have none set)
    channel_on = rng.random(n) > 0.15  # ~85% belong to some channel
    channel_ix = rng.integers(0, 6, n)
    channels = np.zeros((n, 6), dtype=int)
    channels[np.arange(n)[channel_on], channel_ix[channel_on]] = 1

    # Keyword stats (derived, with noise)
    kw_min_min = rng.integers(-1, 100, n).astype(float)
    kw_max_min = kw_min_min + rng.integers(0, 1000, n)
    kw_avg_min = (kw_min_min + kw_max_min) / 2 + rng.normal(0, 50, n)
    kw_min_max = rng.integers(0, 5000, n).astype(float)
    kw_max_max = kw_min_max + rng.integers(0, 500_000, n)
    kw_avg_max = (kw_min_max + kw_max_max) / 2 + rng.normal(0, 1000, n)
    kw_min_avg = rng.uniform(0, 2000, n)
    kw_max_avg = kw_min_avg + rng.uniform(0, 10_000, n)
    kw_avg_avg = (kw_min_avg + kw_max_avg) / 2 + rng.normal(0, 200, n)

    # Self-reference shares
    self_min = rng.uniform(0, 5000, n)
    self_max = self_min + rng.uniform(0, 100_000, n)
    self_avg = (self_min + self_max) / 2

    # Weekday one-hot
    weekday = _one_hot_row(n, 7, rng)
    is_weekend = weekday[:, 5] | weekday[:, 6]

    # LDA topics (Dirichlet distribution)
    lda = rng.dirichlet(np.ones(5), size=n)

    # Sentiment
    global_subjectivity = np.clip(rng.beta(2, 2, n), 0, 1)
    global_sentiment_polarity = np.clip(rng.normal(0.12, 0.1, n), -1, 1)
    global_rate_positive_words = np.clip(rng.beta(2, 40, n), 0, 1)
    global_rate_negative_words = np.clip(rng.beta(1, 50, n), 0, 1)
    rate_positive_words = np.clip(rng.beta(10, 4, n), 0, 1)
    rate_negative_words = np.clip(1 - rate_positive_words + rng.normal(0, 0.05, n), 0, 1)
    avg_positive_polarity = np.clip(rng.normal(0.35, 0.1, n), 0, 1)
    min_positive_polarity = np.clip(avg_positive_polarity - rng.uniform(0, 0.3, n), 0, 1)
    max_positive_polarity = np.clip(avg_positive_polarity + rng.uniform(0, 0.6, n), 0, 1)
    avg_negative_polarity = np.clip(rng.normal(-0.25, 0.1, n), -1, 0)
    min_negative_polarity = np.clip(avg_negative_polarity - rng.uniform(0, 0.6, n), -1, 0)
    max_negative_polarity = np.clip(avg_negative_polarity + rng.uniform(0, 0.3, n), -1, 0)
    title_subjectivity = np.clip(rng.beta(1, 3, n), 0, 1)
    title_sentiment_polarity = np.clip(rng.normal(0, 0.15, n), -1, 1)
    abs_title_subjectivity = np.abs(title_subjectivity - 0.5)
    abs_title_sentiment_polarity = np.abs(title_sentiment_polarity)

    df = pd.DataFrame(
        {
            "n_tokens_title": n_tokens_title,
            "n_tokens_content": n_tokens_content,
            "n_unique_tokens": n_unique_tokens,
            "n_non_stop_words": n_non_stop_words,
            "n_non_stop_unique_tokens": n_non_stop_unique_tokens,
            "num_hrefs": num_hrefs,
            "num_self_hrefs": num_self_hrefs,
            "num_imgs": num_imgs,
            "num_videos": num_videos,
            "average_token_length": average_token_length,
            "num_keywords": num_keywords,
            "data_channel_is_lifestyle": channels[:, 0],
            "data_channel_is_entertainment": channels[:, 1],
            "data_channel_is_bus": channels[:, 2],
            "data_channel_is_socmed": channels[:, 3],
            "data_channel_is_tech": channels[:, 4],
            "data_channel_is_world": channels[:, 5],
            "kw_min_min": kw_min_min,
            "kw_max_min": kw_max_min,
            "kw_avg_min": kw_avg_min,
            "kw_min_max": kw_min_max,
            "kw_max_max": kw_max_max,
            "kw_avg_max": kw_avg_max,
            "kw_min_avg": kw_min_avg,
            "kw_max_avg": kw_max_avg,
            "kw_avg_avg": kw_avg_avg,
            "self_reference_min_shares": self_min,
            "self_reference_max_shares": self_max,
            "self_reference_avg_sharess": self_avg,
            "weekday_is_monday": weekday[:, 0],
            "weekday_is_tuesday": weekday[:, 1],
            "weekday_is_wednesday": weekday[:, 2],
            "weekday_is_thursday": weekday[:, 3],
            "weekday_is_friday": weekday[:, 4],
            "weekday_is_saturday": weekday[:, 5],
            "weekday_is_sunday": weekday[:, 6],
            "is_weekend": is_weekend,
            "LDA_00": lda[:, 0],
            "LDA_01": lda[:, 1],
            "LDA_02": lda[:, 2],
            "LDA_03": lda[:, 3],
            "LDA_04": lda[:, 4],
            "global_subjectivity": global_subjectivity,
            "global_sentiment_polarity": global_sentiment_polarity,
            "global_rate_positive_words": global_rate_positive_words,
            "global_rate_negative_words": global_rate_negative_words,
            "rate_positive_words": rate_positive_words,
            "rate_negative_words": rate_negative_words,
            "avg_positive_polarity": avg_positive_polarity,
            "min_positive_polarity": min_positive_polarity,
            "max_positive_polarity": max_positive_polarity,
            "avg_negative_polarity": avg_negative_polarity,
            "min_negative_polarity": min_negative_polarity,
            "max_negative_polarity": max_negative_polarity,
            "title_subjectivity": title_subjectivity,
            "title_sentiment_polarity": title_sentiment_polarity,
            "abs_title_subjectivity": abs_title_subjectivity,
            "abs_title_sentiment_polarity": abs_title_sentiment_polarity,
        }
    )

    # Synthesise a `shares` target with plausible dependence on a subset of
    # features. Just enough signal that RF / GBM learn non-trivial structure.
    log_shares = (
        6.5
        + 0.2 * (df["num_hrefs"] / 10)
        + 0.3 * df["is_weekend"]
        + 0.6 * df["data_channel_is_socmed"]
        + 0.4 * df["data_channel_is_tech"]
        - 0.3 * df["data_channel_is_world"]
        + 0.5 * df["global_subjectivity"]
        + 0.4 * df["kw_avg_avg"] / 10_000
        + 0.25 * (df["num_imgs"] + df["num_videos"]) / 10
        + rng.normal(0, 0.8, n)
    )
    df[TARGET] = np.expm1(log_shares).clip(1).astype(int)

    # Final schema check
    missing = [c for c in FEATURES if c not in df.columns]
    assert not missing, f"Missing features: {missing}"
    return df[FEATURES + [TARGET]]


if __name__ == "__main__":
    from .config import DATA_CSV

    df = generate()
    df.to_csv(DATA_CSV, index=False)
    print(f"Wrote {len(df):,} synthetic rows to {DATA_CSV}")
