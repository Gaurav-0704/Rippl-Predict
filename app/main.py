# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""FastAPI entry point for RipplPredict.

All the routes live in app/routes/*. This file is only responsible for:
  - creating the FastAPI instance,
  - mounting the /static directory,
  - loading models on startup (via the registry),
  - including each route module.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from ripplpredict import __version__

from .registry import registry
from .routes import dashboard, meta, predict, tableau, ui

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="RipplPredict",
    description=(
        "Predicts article share counts and popularity, with SHAP "
        "explanations, a 3D PCA dashboard, live URL scoring, and a "
        "Tableau connection hub."
    ),
    version=__version__,
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Keep route registration in one visible place.
app.include_router(meta.router)
app.include_router(predict.router)
app.include_router(dashboard.router)
app.include_router(tableau.router)
app.include_router(ui.router)
