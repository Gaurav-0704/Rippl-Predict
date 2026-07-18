# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Train three regressors and three classifiers, pick the best of each.

Regressors: RandomForest, GradientBoosting, XGBoost.
Classifiers: same three families.

Regression metrics: R^2 on log-shares, plus MAE and RMSE on raw shares.
Classification metrics: accuracy, ROC-AUC, F1.

The winning regressor (by R^2) and classifier (by ROC-AUC) are pickled to
models/. Metrics get written to models/metrics.json. Two extras also run
at the end: a SHAP explainer is fit against the best classifier, and a
3D PCA embedding is cached for the dashboard.

Usage:
    python -m ripplpredict.train                      # real UCI data
    python -m ripplpredict.train --data my.csv        # your own CSV
    python -m ripplpredict.train --synthetic          # toy data, no UCI
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DATA_CSV,
    FEATURE_STATS_PATH,
    METRICS_PATH,
    MODEL_CLS_PATH,
    MODEL_REG_PATH,
    POPULAR_THRESHOLD,
    TARGET,
)
from .preprocessing import (
    ALL_FEATURES,
    clean,
    engineer_features,
    feature_matrix,
    load_dataset,
    make_targets,
)

# XGBoost is optional. On some systems the wheel won't import (missing
# libomp, glibc mismatch, etc.). If the import fails, I skip XGBoost and
# still benchmark the other two families.
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
def regressors() -> dict[str, object]:
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
    return models


def classifiers() -> dict[str, object]:
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )
    return models


# ---------------------------------------------------------------------------
# Benchmark loops
# ---------------------------------------------------------------------------
def benchmark_regressors(X_train, X_val, y_train, y_val) -> tuple[str, Pipeline, dict]:
    results = {}
    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in regressors().items():
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_s = time.time() - t0
        pred_log = pipe.predict(X_val)

        # Metrics on log-shares (training target)
        r2 = r2_score(y_val, pred_log)

        # MAE / RMSE on original share scale
        pred = np.expm1(pred_log).clip(0)
        true = np.expm1(y_val)
        mae = mean_absolute_error(true, pred)
        rmse = float(np.sqrt(mean_squared_error(true, pred)))

        results[name] = {
            "r2_log_shares": round(float(r2), 4),
            "mae_shares": round(float(mae), 1),
            "rmse_shares": round(float(rmse), 1),
            "fit_time_s": round(train_s, 2),
        }
        print(f"  {name:20s} R²={r2:.4f}  MAE={mae:,.0f}  RMSE={rmse:,.0f}")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2
    return best_name, best_pipe, results


def benchmark_classifiers(X_train, X_val, y_train, y_val) -> tuple[str, Pipeline, dict]:
    results = {}
    best_name, best_pipe, best_auc = None, None, -np.inf
    for name, model in classifiers().items():
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_s = time.time() - t0
        pred = pipe.predict(X_val)
        proba = pipe.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, pred)
        auc = roc_auc_score(y_val, proba)
        f1 = f1_score(y_val, pred)
        results[name] = {
            "accuracy": round(float(acc), 4),
            "roc_auc": round(float(auc), 4),
            "f1": round(float(f1), 4),
            "fit_time_s": round(train_s, 2),
        }
        print(f"  {name:20s} ACC={acc:.4f}  AUC={auc:.4f}  F1={f1:.4f}")
        if auc > best_auc:
            best_name, best_pipe, best_auc = name, pipe, auc
    return best_name, best_pipe, results


# ---------------------------------------------------------------------------
# Feature stats, used by the API to default missing fields to the training mean
# ---------------------------------------------------------------------------
def compute_feature_stats(X: pd.DataFrame) -> dict:
    return {
        "mean": X.mean().round(6).to_dict(),
        "std": X.std().round(6).replace(0, 1).to_dict(),
        "min": X.min().round(6).to_dict(),
        "max": X.max().round(6).to_dict(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Train popularity models.")
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic data if the CSV is missing.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        if args.synthetic:
            print(
                f"No CSV at {args.data}. Generating synthetic data. "
                "Run ripplpredict.download_data to get the real UCI set."
            )
            from .synthetic import generate

            df = generate(seed=args.seed)
            args.data.parent.mkdir(exist_ok=True, parents=True)
            df.to_csv(args.data, index=False)
        else:
            print(
                f"No CSV at {args.data}. Run "
                "'python -m ripplpredict.download_data' or pass --synthetic.",
            )
            return 1

    print(f"Loading {args.data} ...")
    df = load_dataset(args.data)
    df = clean(df)
    df = engineer_features(df)
    print(f"  rows after cleaning: {len(df):,}")

    X = feature_matrix(df)
    y_reg, y_cls = make_targets(df)

    X_train, X_val, yr_train, yr_val, yc_train, yc_val = train_test_split(
        X, y_reg, y_cls, test_size=args.test_size, random_state=args.seed
    )

    print("\nRegression benchmark (target: log1p(shares))")
    best_reg_name, reg_pipe, reg_results = benchmark_regressors(
        X_train, X_val, yr_train, yr_val
    )
    print(f"  -> best regressor: {best_reg_name}")

    print(f"\nClassification benchmark (threshold: shares >= {POPULAR_THRESHOLD})")
    best_cls_name, cls_pipe, cls_results = benchmark_classifiers(
        X_train, X_val, yc_train, yc_val
    )
    print(f"  -> best classifier: {best_cls_name}")

    # Save
    joblib.dump(reg_pipe, MODEL_REG_PATH)
    joblib.dump(cls_pipe, MODEL_CLS_PATH)
    FEATURE_STATS_PATH.write_text(
        json.dumps(compute_feature_stats(X), indent=2), encoding="utf-8"
    )

    # Fit SHAP against the classifier and cache global importance.
    print("\nBuilding SHAP + embedding caches ...")
    try:
        from .explain import build_and_save as build_explainer

        build_explainer(cls_pipe, X_train)
        print("  SHAP cache written")
    except Exception as e:  # pragma: no cover
        print(f"  SHAP skipped: {e}")

    # 3D PCA for the dashboard.
    try:
        from .embeddings import build_and_save as build_embedding

        pred_log_full = reg_pipe.predict(X)
        predicted_shares_full = np.expm1(pred_log_full).clip(0)
        build_embedding(X, df[TARGET], predicted_shares_full)
        print("  3D PCA cache written")
    except Exception as e:  # pragma: no cover
        print(f"  PCA skipped: {e}")

    metrics = {
        "n_rows": int(len(df)),
        "n_features": len(ALL_FEATURES),
        "popular_threshold": POPULAR_THRESHOLD,
        "regression": {
            "best_model": best_reg_name,
            "results": reg_results,
        },
        "classification": {
            "best_model": best_cls_name,
            "results": cls_results,
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nSaved:")
    print(f"  {MODEL_REG_PATH}")
    print(f"  {MODEL_CLS_PATH}")
    print(f"  {FEATURE_STATS_PATH}")
    print(f"  {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
