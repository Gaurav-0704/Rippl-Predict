# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""3D PCA of the training set for the dashboard.

Fits PCA(3) on the standardised feature matrix and writes two files:

    models/pca.joblib       - the fitted PCA
    models/embedding.json   - a sampled payload for the dashboard, shaped
                              as {x,y,z, shares, popular, predicted_shares}

Default sample size is 2000 rows so the JSON stays small and the Plotly
scatter stays responsive in the browser.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, POPULAR_THRESHOLD

PCA_PATH = MODELS_DIR / "pca.joblib"
SCALER_PATH = MODELS_DIR / "embedding_scaler.joblib"
EMBEDDING_PATH = MODELS_DIR / "embedding.json"


def build_and_save(
    X: pd.DataFrame,
    shares: pd.Series,
    predicted_shares: np.ndarray,
    sample_size: int = 2000,
) -> None:
    """Fit PCA(3), sample rows, and persist everything."""
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    pca = PCA(n_components=3, random_state=42).fit(X_scaled)
    X3 = pca.transform(X_scaled)

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(pca, PCA_PATH)

    # Sample for the dashboard payload
    rng = np.random.default_rng(42)
    n = min(sample_size, len(X3))
    idx = rng.choice(len(X3), size=n, replace=False)

    payload = {
        "explained_variance_ratio": [
            round(float(v), 4) for v in pca.explained_variance_ratio_
        ],
        "points": [
            {
                "x": round(float(X3[i, 0]), 4),
                "y": round(float(X3[i, 1]), 4),
                "z": round(float(X3[i, 2]), 4),
                "shares": int(shares.iloc[i]),
                "predicted_shares": int(max(0, round(float(predicted_shares[i])))),
                "popular": bool(shares.iloc[i] >= POPULAR_THRESHOLD),
            }
            for i in idx
        ],
    }
    EMBEDDING_PATH.write_text(json.dumps(payload), encoding="utf-8")


def load_embedding() -> dict:
    if not EMBEDDING_PATH.exists():
        return {"explained_variance_ratio": [], "points": []}
    return json.loads(EMBEDDING_PATH.read_text(encoding="utf-8"))
