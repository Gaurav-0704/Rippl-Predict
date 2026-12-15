# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""SHAP values and global feature importance.

SHAP TreeExplainer is fast on tree ensembles (exact in polynomial time)
and gives both per-prediction attributions and a global importance bar
chart. If shap can't be imported (no wheel for this Python version, for
instance), I fall back to the tree's built-in feature_importances_.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .preprocessing import ALL_FEATURES

try:
    import shap

    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False


EXPLAINER_PATH = MODELS_DIR / "explainer.joblib"
GLOBAL_IMPORTANCE_PATH = MODELS_DIR / "global_importance.json"
BACKGROUND_PATH = MODELS_DIR / "shap_background.joblib"


# ---------------------------------------------------------------------------
# Fit the explainer during training
# ---------------------------------------------------------------------------
def build_and_save(model_pipeline, X_train: pd.DataFrame, sample_size: int = 200) -> None:
    """Build a SHAP TreeExplainer (or fallback) and persist it.

    We explain the *final estimator*, not the whole pipeline, so we apply the
    pipeline's scaler to the background manually. This is the recommended
    pattern for SHAP + sklearn Pipelines.
    """
    # Subsample a background so SHAP stays fast
    bg = X_train.sample(
        n=min(sample_size, len(X_train)), random_state=42
    ).reset_index(drop=True)

    # Run the data through every pipeline step except the final estimator
    scaled = bg.copy()
    final_estimator = model_pipeline
    for _name, step in model_pipeline.steps[:-1]:
        scaled = step.transform(scaled)
    final_estimator = model_pipeline.steps[-1][1]

    scaled_df = pd.DataFrame(scaled, columns=ALL_FEATURES)
    joblib.dump(scaled_df, BACKGROUND_PATH)

    global_importance: dict[str, float] = {}

    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(final_estimator, scaled_df)
            shap_values = explainer.shap_values(scaled_df)
            shap_values = _positive_class(shap_values)
            mean_abs = np.mean(np.abs(shap_values), axis=0)
            global_importance = {
                name: float(val) for name, val in zip(ALL_FEATURES, mean_abs, strict=True)
            }
            joblib.dump(explainer, EXPLAINER_PATH)
        except Exception as e:  # pragma: no cover
            print(f"  SHAP failed ({e}); falling back to feature_importances_")
            if hasattr(final_estimator, "feature_importances_"):
                imps = final_estimator.feature_importances_
                global_importance = {
                    name: float(val) for name, val in zip(ALL_FEATURES, imps, strict=True)
                }
    else:
        if hasattr(final_estimator, "feature_importances_"):
            imps = final_estimator.feature_importances_
            global_importance = {
                name: float(val) for name, val in zip(ALL_FEATURES, imps, strict=True)
            }

    # Sort by importance descending and save
    sorted_items = sorted(global_importance.items(), key=lambda kv: -kv[1])
    GLOBAL_IMPORTANCE_PATH.write_text(
        json.dumps(
            {
                "method": "shap" if (HAS_SHAP and EXPLAINER_PATH.exists()) else "tree_builtin",
                "features": [
                    {"name": k, "importance": round(v, 6)} for k, v in sorted_items
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _positive_class(shap_values: Any) -> np.ndarray:
    """Return SHAP values as (n_samples, n_features) for the positive class.

    Depending on the shap version and estimator, binary classifiers return a
    list ``[class0, class1]`` or a 3D array ``(n, features, 2)``. Regressors
    and GBMs return ``(n, features)``. Flattening the 3D case would silently
    interleave the two classes, so normalise it explicitly.
    """
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        arr = arr[..., 1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


# ---------------------------------------------------------------------------
# Inference-time explanation for a single input row
# ---------------------------------------------------------------------------
def explain_row(model_pipeline, x_row: pd.DataFrame) -> dict[str, Any]:
    """Return per-feature SHAP attribution for a single-row DataFrame.

    Shape of x_row: (1, n_features). Returns a list sorted by |shap value|
    descending, plus the base (expected) value so the UI can render a
    waterfall: base + sum(shap) = prediction.
    """
    # Transform through scaler(s)
    scaled = x_row.copy()
    for _name, step in model_pipeline.steps[:-1]:
        scaled = step.transform(scaled)
    scaled_df = pd.DataFrame(scaled, columns=ALL_FEATURES)

    # If we don't have a fitted SHAP explainer, fall back to
    # feature_importances_ × standardized value as a rough proxy.
    if not EXPLAINER_PATH.exists() or not HAS_SHAP:
        estimator = model_pipeline.steps[-1][1]
        if hasattr(estimator, "feature_importances_"):
            imps = estimator.feature_importances_
            vals = scaled_df.iloc[0].values
            contrib = imps * vals
        else:
            contrib = np.zeros(len(ALL_FEATURES))
        base_value = 0.0
        shap_values = contrib
    else:
        explainer = joblib.load(EXPLAINER_PATH)
        sv = explainer.shap_values(scaled_df)
        shap_values = _positive_class(sv)[0]
        try:
            base_value = float(
                explainer.expected_value
                if np.ndim(explainer.expected_value) == 0
                else explainer.expected_value[1]
            )
        except Exception:
            base_value = 0.0

    items = sorted(
        (
            {"feature": name, "value": float(x_row.iloc[0][name]), "shap": float(s)}
            for name, s in zip(ALL_FEATURES, shap_values, strict=True)
        ),
        key=lambda it: -abs(it["shap"]),
    )
    return {"base_value": base_value, "attributions": items[:12]}  # top 12


# ---------------------------------------------------------------------------
# Read back global importance
# ---------------------------------------------------------------------------
def load_global_importance() -> dict[str, Any]:
    if not GLOBAL_IMPORTANCE_PATH.exists():
        return {"method": "none", "features": []}
    return json.loads(GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8"))
