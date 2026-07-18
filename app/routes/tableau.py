# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Tableau-facing endpoints.

/api/tableau/schema and /api/tableau/data feed the Web Data Connector
(for Tableau Desktop), and /api/tableau/data.csv gives Tableau Public
web users a file they can drop onto the canvas.
"""

from __future__ import annotations

import io

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from ..registry import registry

router = APIRouter(tags=["tableau"])


def _rows() -> list[dict]:
    rows = registry.get_tableau_rows()
    if not rows:
        raise HTTPException(
            status_code=503,
            detail="Dataset not built. Run `python -m ripplpredict.train`.",
        )
    return rows


@router.get("/api/tableau/schema")
def schema() -> dict:
    rows = _rows()
    sample = rows[0]
    columns = []
    for key, val in sample.items():
        if isinstance(val, bool):
            dtype = "bool"
        elif isinstance(val, int):
            dtype = "int"
        elif isinstance(val, float):
            dtype = "float"
        else:
            dtype = "string"
        columns.append({"id": key, "dtype": dtype})
    return {"columns": columns}


@router.get("/api/tableau/data")
def data(limit: int = 50_000) -> dict:
    rows = _rows()
    return {
        "rows": rows[:limit],
        "total": len(rows),
        "returned": min(limit, len(rows)),
    }


@router.get("/api/tableau/data.csv", response_class=PlainTextResponse)
def data_csv(limit: int = 50_000) -> PlainTextResponse:
    rows = _rows()
    buf = io.StringIO()
    pd.DataFrame(rows[:limit]).to_csv(buf, index=False)
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=ripplpredict_dataset.csv"
        },
    )
