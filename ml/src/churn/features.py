"""Feature engineering and the sklearn preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain features. Pure function of a single row, so it is safe to
    apply before the train/test split (no information leaks across rows) and
    it is re-implemented 1:1 in the web app (web/src/lib/model.ts)."""
    df = df.copy()
    services = df[C.SERVICE_COLS].eq("Yes").sum(axis=1)
    services += df["InternetService"].ne("No").astype(int)
    df["NumServices"] = services
    df["AvgChargePerMonth"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1), df["MonthlyCharges"])
    # Positive => current bill is higher than the customer's historical average
    df["ChargeDelta"] = df["MonthlyCharges"] - df["AvgChargePerMonth"]
    df["TenureGroup"] = pd.cut(df["tenure"], bins=C.TENURE_BINS, labels=C.TENURE_LABELS).astype(str)
    return df


def feature_lists(engineered: bool = True) -> tuple[list[str], list[str]]:
    num = list(C.NUMERIC) + (C.ENGINEERED_NUMERIC if engineered else [])
    cat = list(C.CATEGORICAL) + (C.ENGINEERED_CATEGORICAL if engineered else [])
    return num, cat


def make_preprocessor(engineered: bool = True, scale: bool = True) -> ColumnTransformer:
    num, cat = feature_lists(engineered)
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        verbose_feature_names_out=False,
    )
