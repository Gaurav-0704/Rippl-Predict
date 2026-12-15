# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Pydantic request and response schemas.

Callers only have to supply the features they know. Missing features
fall back to the training-set mean loaded from
models/feature_stats.json.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, HttpUrl


class PredictRequest(BaseModel):
    """A sparse set of features; anything omitted is imputed."""

    features: dict[str, float] = Field(
        default_factory=dict,
        description="Mapping of feature name to value. Missing features "
        "default to the training-set mean.",
    )
    explain: bool = Field(
        default=False,
        description="If true, include SHAP attributions in the response.",
    )


class PredictUrlRequest(BaseModel):
    url: HttpUrl = Field(
        max_length=2048, description="Public http(s) article URL to scrape and score."
    )
    explain: bool = Field(default=True)


class RegressionPrediction(BaseModel):
    predicted_shares: int = Field(description="Predicted number of Mashable shares.")
    log_shares: float = Field(description="Model output in log1p(shares) space.")


class ClassificationPrediction(BaseModel):
    popular: bool = Field(
        description="True iff the predicted share count meets the 'popular' threshold."
    )
    popular_probability: float = Field(
        ge=0, le=1, description="Model's estimated P(popular)."
    )
    threshold: int = Field(description="Share-count threshold used for the label.")


class AttributionItem(BaseModel):
    feature: str
    value: float
    shap: float


class Explanation(BaseModel):
    base_value: float
    attributions: list[AttributionItem]


class PredictResponse(BaseModel):
    regression: RegressionPrediction
    classification: ClassificationPrediction
    used_defaults_for: list[str] = Field(
        description="Feature names that were imputed with defaults."
    )
    feature_count: int = Field(description="Total number of features consumed.")
    explanation: Explanation | None = None
    source: dict[str, str] | None = Field(
        default=None,
        description="Metadata about the input source (e.g. scraped URL title).",
    )


class MetricsResponse(BaseModel):
    """Model card / metrics from the last training run."""

    regression: dict[str, Any]
    classification: dict[str, Any]
    n_rows: int
    n_features: int
    popular_threshold: int


class FeatureInfo(BaseModel):
    name: str
    mean: float
    min: float
    max: float


class FeaturesResponse(BaseModel):
    features: list[FeatureInfo]
    count: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str
