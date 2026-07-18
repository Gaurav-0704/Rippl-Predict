# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Dashboard data + refresh endpoints.

The HTML page lives in app/static/dashboard.html and is served by the
ui router. This module only handles the JSON payload the page fetches.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..registry import registry

router = APIRouter(tags=["dashboard"])


@router.get("/dashboard/data")
def dashboard_data() -> dict:
    return registry.get_dashboard()


@router.post("/dashboard/refresh")
def dashboard_refresh() -> dict:
    registry.invalidate()
    return {"status": "cache-invalidated"}
