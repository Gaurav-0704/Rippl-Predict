# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Unit tests for preprocessing and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ripplpredict.config import FEATURES, POPULAR_THRESHOLD, TARGET
from ripplpredict.preprocessing import (
    ALL_FEATURES,
    ENGINEERED_FEATURES,
    clean,
    engineer_features,
    feature_matrix,
    make_targets,
)
from ripplpredict.synthetic import generate


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate(n_rows=500, seed=7)


def test_synthetic_schema_matches_canonical(df):
    for col in FEATURES + [TARGET]:
        assert col in df.columns, f"missing {col}"
    assert len(FEATURES) == 58


def test_clean_drops_empty_articles(df):
    dirty = df.copy()
    dirty.loc[dirty.index[:5], "n_tokens_content"] = 0
    cleaned = clean(dirty)
    assert (cleaned["n_tokens_content"] > 0).all()
    assert len(cleaned) == len(df) - 5


def test_clean_drops_nans(df):
    dirty = df.copy()
    dirty.loc[dirty.index[0], "kw_avg_avg"] = np.nan
    cleaned = clean(dirty)
    assert not cleaned.isna().any().any()


def test_engineered_features_present(df):
    out = engineer_features(clean(df))
    for col in ENGINEERED_FEATURES:
        assert col in out.columns
    # hrefs_per_token should be bounded below by 0
    assert (out["hrefs_per_token"] >= 0).all()


def test_feature_matrix_column_order(df):
    out = engineer_features(clean(df))
    X = feature_matrix(out)
    assert list(X.columns) == ALL_FEATURES


def test_make_targets_shapes_and_values(df):
    cleaned = clean(df)
    y_reg, y_cls = make_targets(cleaned)
    assert len(y_reg) == len(cleaned)
    assert len(y_cls) == len(cleaned)
    # Regression target is log1p(shares)
    np.testing.assert_allclose(np.expm1(y_reg), cleaned[TARGET], rtol=1e-5)
    # Classification target matches threshold
    expected = (cleaned[TARGET] >= POPULAR_THRESHOLD).astype(int)
    pd.testing.assert_series_equal(
        y_cls.reset_index(drop=True), expected.reset_index(drop=True), check_names=False
    )
