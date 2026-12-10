"""Unit tests: run with `pytest ml/tests` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config as C  # noqa: E402
from churn.data import clean, load_raw  # noqa: E402
from churn.export import export_pipeline, predict_exported  # noqa: E402
from churn.features import add_features  # noqa: E402
from churn.modeling import candidate_models, choose_thresholds, mcnemar, pipe  # noqa: E402


@pytest.fixture(scope="module")
def df():
    d, _ = clean(load_raw())
    return add_features(d)


def test_cleaning_log():
    d, log = clean(load_raw())
    assert log["rows_in"] == log["rows_out"] == 7043
    assert log["blank_total_charges"] == 11 and log["blank_total_charges_all_tenure_zero"]
    assert d.isna().sum().sum() == 0
    assert set(d[C.TARGET].unique()) == {0, 1}
    assert C.ID_COL not in d.columns


def test_engineered_features(df):
    row = df.iloc[0]
    assert row.NumServices >= 0
    new = df[df.tenure == 0]
    assert np.allclose(new.AvgChargePerMonth, new.MonthlyCharges)
    assert set(df.TenureGroup.unique()) <= set(C.TENURE_LABELS)


@pytest.mark.parametrize("name", ["Logistic Regression", "Gradient Boosting", "Random Forest"])
def test_export_matches_sklearn(df, name):
    X, y = df.drop(columns=[C.TARGET]).head(1500), df[C.TARGET].head(1500)
    model = candidate_models()[name]
    if name == "Random Forest":
        model.set_params(n_estimators=20)
    p = pipe(model).fit(X, y)
    exported = export_pipeline(p, name)
    rows = X.tail(100)
    ours = np.array([predict_exported(exported, r) for r in rows.to_dict("records")])
    assert np.abs(ours - p.predict_proba(rows)[:, 1]).max() < 1e-5


def test_thresholds_are_in_range():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.random(500) * 0.4, 0, 1)
    t = choose_thresholds(y, p)
    assert 0.05 <= t["cost_optimal"] <= t["f1_optimal"] + 0.5 and 0.05 <= t["f1_optimal"] <= 0.95


def test_mcnemar_identical_models():
    y = np.array([0, 1, 1, 0, 1])
    r = mcnemar(y, y, y)
    assert r["p_value"] == 1.0
