"""Loading and cleaning the IBM Telco Customer Churn dataset."""
from __future__ import annotations

import urllib.request

import pandas as pd

from . import config as C


def download(force: bool = False) -> None:
    """Download the raw CSV if it is not already present."""
    if C.DATA_RAW.exists() and not force:
        return
    C.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(C.DATA_URL, C.DATA_RAW)


def load_raw() -> pd.DataFrame:
    download()
    return pd.read_csv(C.DATA_RAW)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy plus a log of every cleaning step applied.

    Steps
    -----
    1. Strip whitespace from string columns.
    2. TotalCharges is stored as text; 11 rows hold a blank string. All of them
       are brand-new customers (tenure == 0) that have not been billed yet, so
       the correct value is 0, not a mean/median imputation.
    3. SeniorCitizen is 0/1 while every other flag is Yes/No: recode for
       consistency so it is treated as a categorical variable.
    4. Drop exact duplicate rows (ignoring the ID) and the ID column itself.
    5. Encode the target as 1 (churned) / 0 (stayed).
    """
    log: dict = {"rows_in": int(len(df))}
    df = df.copy()

    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    blank_tc = df["TotalCharges"] == ""
    log["blank_total_charges"] = int(blank_tc.sum())
    log["blank_total_charges_all_tenure_zero"] = bool((df.loc[blank_tc, "tenure"] == 0).all())
    df.loc[blank_tc, "TotalCharges"] = "0"
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).astype(str)

    dup_mask = df.drop(columns=[C.ID_COL]).duplicated()
    log["duplicate_rows_ignoring_id"] = int(dup_mask.sum())
    # Duplicates here are different customers with identical attributes
    # (IDs differ), so they are legitimate observations and are kept.

    log["missing_values_after_cleaning"] = int(df.isna().sum().sum())
    df[C.TARGET] = (df[C.TARGET] == "Yes").astype(int)
    df = df.drop(columns=[C.ID_COL])
    log["rows_out"] = int(len(df))
    log["churn_rate"] = float(df[C.TARGET].mean())
    return df, log
