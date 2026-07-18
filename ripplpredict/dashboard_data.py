# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Build the JSON payload the /dashboard page fetches.

Built once on first request and cached in the Registry. POST
/dashboard/refresh invalidates the cache after retraining.

The payload has these keys:
    embedding         3D scatter points and explained variance
    importance        global feature importance from explain.py
    correlation       top 20 features by |corr(shares)|
    roc, pr           ROC and precision-recall curves for the classifier
    pred_vs_actual    sample of (actual_shares, predicted_shares)
    model_comparison  per-model metrics table from models/metrics.json
    feature_stats     min / mean / max per feature
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import (
    FEATURE_STATS_PATH,
    METRICS_PATH,
    MODEL_CLS_PATH,
    MODEL_REG_PATH,
    MODELS_DIR,
    POPULAR_THRESHOLD,
)
from .embeddings import load_embedding
from .explain import load_global_importance
from .preprocessing import (
    ALL_FEATURES,
    clean,
    engineer_features,
    feature_matrix,
    load_dataset,
    make_targets,
)


def _sample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 120):
    """Downsample a curve to a readable number of points."""
    n = len(xs)
    if n <= max_points:
        return xs.tolist(), ys.tolist()
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return xs[idx].tolist(), ys[idx].tolist()


def build() -> dict:
    """Recompute all dashboard payloads from disk artefacts + dataset."""
    payload: dict = {}

    # -- Embedding (cached) -----------------------------------------------
    payload["embedding"] = load_embedding()

    # -- Global importance -------------------------------------------------
    payload["importance"] = load_global_importance()

    # -- Dataset-derived views ---------------------------------------------
    try:
        df = engineer_features(clean(load_dataset()))
    except FileNotFoundError:
        df = None

    if df is not None and len(df) > 0:
        X = feature_matrix(df)
        y_reg, y_cls = make_targets(df)

        # Correlation top-20
        corr = (
            X.assign(shares=df["shares"].astype(float))
            .corr(numeric_only=True)["shares"]
            .drop("shares")
            .sort_values(key=lambda s: s.abs(), ascending=False)
            .head(20)
        )
        payload["correlation"] = [
            {"feature": name, "correlation": round(float(v), 4)}
            for name, v in corr.items()
        ]

        # ROC / PR
        if MODEL_CLS_PATH.exists():
            cls = joblib.load(MODEL_CLS_PATH)
            proba = cls.predict_proba(X)[:, 1]
            fpr, tpr, _ = roc_curve(y_cls, proba)
            prec, rec, _ = precision_recall_curve(y_cls, proba)
            roc_x, roc_y = _sample_curve(fpr, tpr)
            pr_x, pr_y = _sample_curve(rec, prec)
            from sklearn.metrics import auc

            payload["roc"] = {"x": roc_x, "y": roc_y, "auc": round(auc(fpr, tpr), 4)}
            payload["pr"] = {"x": pr_x, "y": pr_y, "auc": round(auc(rec, prec), 4)}

        # Predicted-vs-actual (sampled)
        if MODEL_REG_PATH.exists():
            reg = joblib.load(MODEL_REG_PATH)
            pred_log = reg.predict(X)
            pred = np.expm1(pred_log).clip(0).astype(int)
            rng = np.random.default_rng(7)
            n = min(1500, len(df))
            idx = rng.choice(len(df), size=n, replace=False)
            payload["pred_vs_actual"] = [
                {"actual": int(df["shares"].iloc[i]), "predicted": int(pred[i])}
                for i in idx
            ]

    # -- Model comparison --------------------------------------------------
    if METRICS_PATH.exists():
        payload["model_comparison"] = json.loads(
            METRICS_PATH.read_text(encoding="utf-8")
        )

    # -- Feature stats -----------------------------------------------------
    if FEATURE_STATS_PATH.exists():
        payload["feature_stats"] = json.loads(
            FEATURE_STATS_PATH.read_text(encoding="utf-8")
        )

    payload["popular_threshold"] = POPULAR_THRESHOLD
    payload["features"] = ALL_FEATURES
    return payload
