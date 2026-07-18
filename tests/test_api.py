# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""End-to-end tests for every FastAPI route."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.registry import registry


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Core / meta
# ---------------------------------------------------------------------------
def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("ok", "degraded")
    assert "version" in body


def test_features_endpoint(client):
    if not registry.loaded:
        pytest.skip("models not loaded. run `python -m ripplpredict.train`")
    res = client.get("/features")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] >= 58
    names = [f["name"] for f in body["features"]]
    assert "n_tokens_title" in names
    assert "is_weekend" in names


def test_metrics_endpoint(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.get("/metrics")
    assert res.status_code == 200
    body = res.json()
    assert "regression" in body
    assert "classification" in body
    assert body["popular_threshold"] == 1400


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------
def test_predict_empty_features_uses_defaults(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.post("/predict", json={"features": {}})
    assert res.status_code == 200
    body = res.json()
    assert body["regression"]["predicted_shares"] >= 0
    assert 0.0 <= body["classification"]["popular_probability"] <= 1.0
    assert len(body["used_defaults_for"]) == body["feature_count"]


def test_predict_partial_features(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    payload = {
        "features": {
            "n_tokens_title": 10, "n_tokens_content": 600,
            "num_hrefs": 8, "is_weekend": 1, "data_channel_is_tech": 1,
        }
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert len(body["used_defaults_for"]) == body["feature_count"] - 5


def test_predict_unknown_feature_rejected(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.post(
        "/predict",
        json={"features": {"n_tokens_title": 10, "not_a_feature": 1}},
    )
    assert res.status_code == 422


def test_predict_with_explain(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.post(
        "/predict",
        json={"features": {"n_tokens_title": 10, "is_weekend": 0}, "explain": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body.get("explanation") is not None
    atts = body["explanation"]["attributions"]
    assert len(atts) >= 1
    assert "feature" in atts[0]
    assert "shap" in atts[0]


# ---------------------------------------------------------------------------
# /dashboard
# ---------------------------------------------------------------------------
def test_dashboard_page(client):
    res = client.get("/dashboard")
    assert res.status_code == 200
    assert "RipplPredict" in res.text


def test_dashboard_data(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.get("/dashboard/data")
    assert res.status_code == 200
    body = res.json()
    assert "embedding" in body
    assert "importance" in body
    # Embedding should have points (from src/embeddings.py)
    assert body["embedding"]["points"], "embedding.points should not be empty"


# ---------------------------------------------------------------------------
# /tableau
# ---------------------------------------------------------------------------
def test_tableau_wdc_page(client):
    res = client.get("/tableau")
    assert res.status_code == 200
    assert "Web Data Connector" in res.text or "Tableau" in res.text


def test_tableau_schema(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.get("/api/tableau/schema")
    assert res.status_code == 200
    cols = res.json()["columns"]
    col_ids = {c["id"] for c in cols}
    # A few sentinel columns from src/export.py
    assert "shares" in col_ids
    assert "predicted_shares" in col_ids
    assert "pca_x" in col_ids


def test_tableau_data_csv(client):
    if not registry.loaded:
        pytest.skip("models not loaded")
    res = client.get("/api/tableau/data.csv?limit=5")
    assert res.status_code == 200
    # First line is the CSV header
    first_line = res.text.splitlines()[0]
    assert "shares" in first_line
    assert "pca_x" in first_line


# ---------------------------------------------------------------------------
# Main UI: dashboard at /, predict UI at /predict
# ---------------------------------------------------------------------------
def test_root_serves_dashboard(client):
    res = client.get("/")
    assert res.status_code == 200
    # / serves the dashboard, not the predict UI.
    assert "RipplPredict" in res.text
    assert "PCA projection" in res.text


def test_predict_page_served(client):
    res = client.get("/predict")
    assert res.status_code == 200
    # The predict UI should have the URL/feature tabs
    assert "From article URL" in res.text
    assert "From features" in res.text


def test_tableau_page_csv_button(client):
    """Tableau hub should foreground the CSV download path."""
    res = client.get("/tableau")
    assert res.status_code == 200
    assert "/api/tableau/data.csv" in res.text
    assert "Tableau Public" in res.text
