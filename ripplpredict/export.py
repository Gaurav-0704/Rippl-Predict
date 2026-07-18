# Copyright (c) 2026 Gaurav Singh Thakur
# Licensed under the MIT License. See LICENSE.
"""Tableau exports.

Writes two files you can point Tableau at:

  data/tableau_dataset.csv   - features + shares + predicted_shares +
                                popular + pca_x/y/z. This is the file to
                                drop onto Tableau Public on the web.
  data/tableau_dataset.hyper - Tableau's native extract format. Only
                                written if tableauhyperapi is installed.

Usage:
    python -m ripplpredict.train     # produces models/
    python -m ripplpredict.export    # writes the two files above
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, MODELS_DIR, POPULAR_THRESHOLD
from .preprocessing import (
    ALL_FEATURES,
    clean,
    engineer_features,
    feature_matrix,
    load_dataset,
    make_targets,
)

TABLEAU_CSV = DATA_DIR / "tableau_dataset.csv"
TABLEAU_HYPER = DATA_DIR / "tableau_dataset.hyper"


def build_dataset() -> pd.DataFrame:
    """Return the Tableau-friendly DataFrame (feats + target + predictions + PCA)."""
    import joblib

    df = engineer_features(clean(load_dataset()))
    X = feature_matrix(df)
    y_reg, y_cls = make_targets(df)

    # Model predictions
    reg = joblib.load(MODELS_DIR / "regressor.joblib")
    pred_log = reg.predict(X)
    predicted_shares = np.expm1(pred_log).clip(0).astype(int)

    # 3D PCA (reuse if available, else fit ad-hoc)
    pca_path = MODELS_DIR / "pca.joblib"
    scaler_path = MODELS_DIR / "embedding_scaler.joblib"
    if pca_path.exists() and scaler_path.exists():
        pca = joblib.load(pca_path)
        scaler = joblib.load(scaler_path)
        X3 = pca.transform(scaler.transform(X))
    else:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(X)
        pca = PCA(n_components=3, random_state=42).fit(scaler.transform(X))
        X3 = pca.transform(scaler.transform(X))

    out = X.copy()
    out["shares"] = df["shares"].astype(int).values
    out["predicted_shares"] = predicted_shares
    out["popular"] = (out["shares"] >= POPULAR_THRESHOLD).astype(int)
    out["pca_x"] = X3[:, 0]
    out["pca_y"] = X3[:, 1]
    out["pca_z"] = X3[:, 2]
    out["channel"] = _readable_channel(df)
    out["day_of_week"] = _readable_weekday(df)
    return out


def _readable_channel(df: pd.DataFrame) -> pd.Series:
    """Collapse the 6 channel one-hots into a single categorical column."""
    channels = {
        "data_channel_is_lifestyle": "Lifestyle",
        "data_channel_is_entertainment": "Entertainment",
        "data_channel_is_bus": "Business",
        "data_channel_is_socmed": "Social Media",
        "data_channel_is_tech": "Tech",
        "data_channel_is_world": "World",
    }
    out = pd.Series(["Other"] * len(df), index=df.index)
    for col, label in channels.items():
        out[df[col] == 1] = label
    return out.values


def _readable_weekday(df: pd.DataFrame) -> pd.Series:
    days = [
        ("weekday_is_monday", "Mon"),
        ("weekday_is_tuesday", "Tue"),
        ("weekday_is_wednesday", "Wed"),
        ("weekday_is_thursday", "Thu"),
        ("weekday_is_friday", "Fri"),
        ("weekday_is_saturday", "Sat"),
        ("weekday_is_sunday", "Sun"),
    ]
    out = pd.Series([""] * len(df), index=df.index)
    for col, label in days:
        out[df[col] == 1] = label
    return out.values


def write_csv(out: pd.DataFrame, path: Path = TABLEAU_CSV) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(path, index=False)


def write_hyper(out: pd.DataFrame, path: Path = TABLEAU_HYPER) -> bool:
    """Write a Tableau Hyper extract. Returns True if successful."""
    try:
        from tableauhyperapi import (
            HyperProcess,
            Telemetry,
            Connection,
            CreateMode,
            TableDefinition,
            TableName,
            SqlType,
            Inserter,
        )
    except Exception as e:
        print(
            f"  .hyper export skipped ({type(e).__name__}: {e}). "
            "Install `tableauhyperapi` to enable.",
            file=sys.stderr,
        )
        return False

    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        path.unlink()

    columns = []
    for col, dtype in out.dtypes.items():
        if pd.api.types.is_integer_dtype(dtype):
            sqltype = SqlType.big_int()
        elif pd.api.types.is_float_dtype(dtype):
            sqltype = SqlType.double()
        else:
            sqltype = SqlType.text()
        columns.append(TableDefinition.Column(col, sqltype))

    table = TableDefinition(table_name=TableName("Extract", "Articles"), columns=columns)

    with HyperProcess(telemetry=Telemetry.SEND_USAGE_DATA_TO_TABLEAU) as hp:
        with Connection(endpoint=hp.endpoint, database=path, create_mode=CreateMode.CREATE) as conn:
            conn.catalog.create_schema("Extract")
            conn.catalog.create_table(table)
            with Inserter(conn, table) as ins:
                ins.add_rows(out.itertuples(index=False, name=None))
                ins.execute()
    return True


def main() -> int:
    out = build_dataset()
    write_csv(out)
    print(f"Wrote CSV: {TABLEAU_CSV} ({len(out):,} rows)")
    if write_hyper(out):
        print(f"Wrote Hyper: {TABLEAU_HYPER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
