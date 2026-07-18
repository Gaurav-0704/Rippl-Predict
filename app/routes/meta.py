# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Basic status and schema endpoints: /health, /metrics, /features."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ripplpredict import __version__
from ripplpredict.preprocessing import ALL_FEATURES

from ..registry import registry
from ..schemas import (
    FeatureInfo,
    FeaturesResponse,
    HealthResponse,
    MetricsResponse,
)

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if registry.loaded else "degraded",
        models_loaded=registry.loaded,
        version=__version__,
    )


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    if not registry.metrics:
        raise HTTPException(
            status_code=503,
            detail="No metrics yet. Run `python -m ripplpredict.train` first.",
        )
    return MetricsResponse(**registry.metrics)


@router.get("/features", response_model=FeaturesResponse)
def features() -> FeaturesResponse:
    if not registry.feature_stats:
        raise HTTPException(status_code=503, detail="Feature stats unavailable.")
    stats = registry.feature_stats
    items = [
        FeatureInfo(
            name=name,
            mean=stats["mean"][name],
            min=stats["min"][name],
            max=stats["max"][name],
        )
        for name in ALL_FEATURES
    ]
    return FeaturesResponse(features=items, count=len(items))
