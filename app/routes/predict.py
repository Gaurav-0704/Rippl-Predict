# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Prediction endpoints: feature-dict and article-URL inputs.

Missing features fall back to the training-set mean. Set `explain=true`
on the request body to get per-feature SHAP attributions.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from ripplpredict.config import POPULAR_THRESHOLD
from ripplpredict.preprocessing import ALL_FEATURES

from ..registry import registry
from ..schemas import (
    ClassificationPrediction,
    Explanation,
    PredictRequest,
    PredictResponse,
    PredictUrlRequest,
    RegressionPrediction,
)

router = APIRouter(tags=["predict"])
log = logging.getLogger("ripplpredict")


def _fill_row(partial: dict[str, float]) -> tuple[pd.DataFrame, list[str]]:
    """Build a 1-row DataFrame, filling gaps with training means."""
    means = registry.feature_stats.get("mean", {})
    defaults: list[str] = []
    row: dict[str, float] = {}
    for name in ALL_FEATURES:
        if name in partial:
            row[name] = float(partial[name])
        else:
            row[name] = float(means.get(name, 0.0))
            defaults.append(name)
    return pd.DataFrame([row], columns=ALL_FEATURES), defaults


def _score(X: pd.DataFrame, want_explain: bool) -> dict:
    log_shares = float(registry.regressor.predict(X)[0])
    shares = int(max(0, round(np.expm1(log_shares))))
    proba = float(registry.classifier.predict_proba(X)[0, 1])
    popular = bool(shares >= POPULAR_THRESHOLD)

    explanation = None
    if want_explain:
        try:
            from ripplpredict.explain import explain_row

            raw = explain_row(registry.classifier, X)
            explanation = Explanation(
                base_value=round(raw["base_value"], 4),
                attributions=[
                    {
                        "feature": a["feature"],
                        "value": round(a["value"], 4),
                        "shap": round(a["shap"], 4),
                    }
                    for a in raw["attributions"]
                ],
            )
        except Exception:
            log.exception("SHAP explanation failed")

    return {
        "regression": RegressionPrediction(
            predicted_shares=shares, log_shares=round(log_shares, 4)
        ),
        "classification": ClassificationPrediction(
            popular=popular,
            popular_probability=round(proba, 4),
            threshold=POPULAR_THRESHOLD,
        ),
        "explanation": explanation,
    }


def _require_models() -> None:
    if not registry.loaded:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run `python -m ripplpredict.train`.",
        )


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    _require_models()
    unknown = [f for f in req.features if f not in ALL_FEATURES]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown feature(s): {unknown}. See GET /features.",
        )
    X, defaults = _fill_row(req.features)
    scored = _score(X, want_explain=req.explain)
    return PredictResponse(
        **scored, used_defaults_for=defaults, feature_count=len(ALL_FEATURES)
    )


@router.post("/predict/url", response_model=PredictResponse)
def predict_url(req: PredictUrlRequest) -> PredictResponse:
    _require_models()
    from ripplpredict.safe_fetch import FetchError, UnsafeURLError
    from ripplpredict.scrape import extract_features

    try:
        scraped, meta = extract_features(str(req.url))
    except UnsafeURLError as e:
        raise HTTPException(status_code=400, detail=f"URL not allowed: {e}") from e
    except (FetchError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Scrape failed: {e}") from e
    except Exception as e:
        # Do not echo arbitrary exception text (it can leak internals).
        log.exception("Unexpected error scraping URL")
        raise HTTPException(status_code=400, detail="Scrape failed.") from e

    X, defaults = _fill_row(scraped)
    scored = _score(X, want_explain=req.explain)
    return PredictResponse(
        **scored,
        used_defaults_for=defaults,
        feature_count=len(ALL_FEATURES),
        source=meta,
    )
