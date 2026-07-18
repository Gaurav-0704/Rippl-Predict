# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Fetch the UCI Online News Popularity dataset.

Tries three sources in order:

    1. The UCI ML Repository zip (authoritative).
    2. The ucimlrepo package (a Python wrapper around UCI's HTTP API).
    3. OpenML via sklearn.datasets.fetch_openml.

If all three fail - usually because the host network blocks the
endpoints - the script prints manual-download instructions. Whatever
source worked, the result is saved to data/OnlineNewsPopularity.csv
with column names stripped of leading whitespace.

Usage:
    python -m ripplpredict.download_data
"""

from __future__ import annotations

import io
import sys
import zipfile

import pandas as pd

from .config import DATA_CSV, DATA_DIR, FEATURES, NON_PREDICTIVE, TARGET

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00332/OnlineNewsPopularity.zip"
)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # The UCI CSV has a leading space on every column (" n_tokens_title").
    df = df.rename(columns=lambda c: c.strip())
    # Drop non-predictive columns if present.
    keep = [c for c in df.columns if c not in NON_PREDICTIVE]
    return df[keep]


def _try_direct_zip() -> pd.DataFrame | None:
    """Download the UCI zip directly."""
    try:
        import urllib.request

        print(f"[1/3] Trying {UCI_ZIP_URL} ...")
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=30) as resp:  # noqa: S310
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            name = next(
                n for n in zf.namelist() if n.endswith("OnlineNewsPopularity.csv")
            )
            with zf.open(name) as f:
                return pd.read_csv(f)
    except Exception as e:  # pragma: no cover - network-dependent
        print(f"    direct UCI zip failed: {e}")
        return None


def _try_ucimlrepo() -> pd.DataFrame | None:
    """Use the ucimlrepo package (wraps the UCI REST API)."""
    try:
        print("[2/3] Trying ucimlrepo package ...")
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=332)
        X = ds.data.features
        y = ds.data.targets
        return pd.concat([X, y], axis=1)
    except Exception as e:  # pragma: no cover - network-dependent
        print(f"    ucimlrepo failed: {e}")
        return None


def _try_openml() -> pd.DataFrame | None:
    """Fetch from OpenML via scikit-learn."""
    try:
        print("[3/3] Trying OpenML ...")
        from sklearn.datasets import fetch_openml

        ds = fetch_openml(name="OnlineNewsPopularity", version=1, as_frame=True)
        df = ds.data.copy()
        df[TARGET] = ds.target.astype(int)
        return df
    except Exception as e:  # pragma: no cover - network-dependent
        print(f"    OpenML failed: {e}")
        return None


def fetch() -> pd.DataFrame:
    """Return the dataset as a DataFrame, trying sources in order."""
    for fn in (_try_direct_zip, _try_ucimlrepo, _try_openml):
        df = fn()
        if df is not None:
            return _normalize_columns(df)
    raise RuntimeError(
        "All download sources failed. If your network is restricted, download "
        "the CSV manually from "
        "https://archive.ics.uci.edu/dataset/332/online+news+popularity and "
        f"place it at {DATA_CSV}."
    )


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    if DATA_CSV.exists():
        print(f"Dataset already present at {DATA_CSV}. Delete it to re-fetch.")
        return 0

    try:
        df = fetch()
    except RuntimeError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1

    # Sanity-check schema
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        print(f"WARNING: missing expected columns: {missing}", file=sys.stderr)

    df.to_csv(DATA_CSV, index=False)
    print(f"Saved {len(df):,} rows × {len(df.columns)} columns to {DATA_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
