# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Serve the static HTML pages: dashboard (/), predict UI (/predict),
and the Tableau connection hub (/tableau)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["ui"])

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _serve(filename: str, fallback: str) -> HTMLResponse:
    path = STATIC_DIR / filename
    if not path.exists():
        return HTMLResponse(fallback, status_code=503)
    return HTMLResponse(path.read_text(encoding="utf-8"))


@router.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    return _serve(
        "dashboard.html",
        "<h1>RipplPredict</h1><p>Dashboard not bundled. "
        "Try <a href='/docs'>/docs</a>.</p>",
    )


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard_page() -> HTMLResponse:
    return _serve(
        "dashboard.html",
        "<h1>Dashboard missing</h1>",
    )


@router.get("/predict", response_class=HTMLResponse)
def predict_page() -> HTMLResponse:
    return _serve(
        "index.html",
        "<h1>Predict UI missing</h1>",
    )


@router.get("/tableau", response_class=HTMLResponse)
def tableau_page() -> HTMLResponse:
    return _serve(
        "wdc.html",
        "<h1>Tableau hub missing</h1>",
    )
