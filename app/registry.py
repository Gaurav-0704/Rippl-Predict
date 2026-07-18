# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""In-memory cache for the trained models and derived payloads.

Everything that is expensive to load or compute (joblib pickles, the
dashboard bundle, the Tableau dataset) lives on a single Registry
instance. The FastAPI lifespan hook populates it once at startup.
"""

from __future__ import annotations

import json
import logging

import joblib

from ripplpredict.config import (
    FEATURE_STATS_PATH,
    METRICS_PATH,
    MODEL_CLS_PATH,
    MODEL_REG_PATH,
)

log = logging.getLogger("ripplpredict")


class Registry:
    def __init__(self) -> None:
        self.regressor = None
        self.classifier = None
        self.feature_stats: dict[str, dict[str, float]] = {}
        self.metrics: dict = {}
        self.dashboard: dict | None = None
        self.tableau_rows: list[dict] | None = None
        self.loaded = False

    def load(self) -> None:
        try:
            self.regressor = joblib.load(MODEL_REG_PATH)
            self.classifier = joblib.load(MODEL_CLS_PATH)
            self.feature_stats = json.loads(
                FEATURE_STATS_PATH.read_text(encoding="utf-8")
            )
            if METRICS_PATH.exists():
                self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            self.loaded = True
            log.info("Loaded models from %s", MODEL_REG_PATH.parent)
        except FileNotFoundError as e:
            log.warning(
                "Model files missing (%s). Run `python -m ripplpredict.train`.", e
            )
        except Exception:
            log.exception("Model load failed")

    def get_dashboard(self) -> dict:
        if self.dashboard is None:
            try:
                from ripplpredict.dashboard_data import build

                self.dashboard = build()
            except Exception:
                log.exception("Dashboard build failed")
                self.dashboard = {"error": "dashboard unavailable"}
        return self.dashboard

    def get_tableau_rows(self) -> list[dict]:
        if self.tableau_rows is None:
            try:
                from ripplpredict.export import build_dataset

                self.tableau_rows = build_dataset().to_dict(orient="records")
            except FileNotFoundError:
                self.tableau_rows = []
            except Exception:
                log.exception("Tableau dataset build failed")
                self.tableau_rows = []
        return self.tableau_rows

    def invalidate(self) -> None:
        self.dashboard = None
        self.tableau_rows = None


# One shared instance used by every route module.
registry = Registry()
