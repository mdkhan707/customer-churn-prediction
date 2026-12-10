"""End-to-end pipeline: data -> EDA -> statistics -> modelling -> evaluation -> export.

Usage:
    python ml/run_pipeline.py          # full run (~3-6 min on a laptop)
    python ml/run_pipeline.py --fast   # skip hyper-parameter search (for quick checks)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "src"))

from churn import config as C  # noqa: E402
from churn import eda, export, modeling  # noqa: E402
from churn.data import clean, load_raw  # noqa: E402
from churn.features import add_features  # noqa: E402


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)  # NaN is not valid JSON
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(fast: bool = False) -> None:
    t0 = time.time()
    for p in (C.FIGURES, C.WEB_DATA, C.DATA_PROCESSED, C.MODELS):
        p.mkdir(parents=True, exist_ok=True)

    # 1. Data ------------------------------------------------------------
    raw = load_raw()
    df, clean_log = clean(raw)
    df = add_features(df)
    df.to_csv(C.DATA_PROCESSED / "telco_clean.csv", index=False)
    print(f"[data] {clean_log}")

    # 2. EDA + statistics -------------------------------------------------
    eda.make_figures(df)
    cat_cols = C.CATEGORICAL + C.ENGINEERED_CATEGORICAL
    num_cols = C.NUMERIC + C.ENGINEERED_NUMERIC
    n_tests = len(cat_cols) + len(num_cols)
    cat_tests = eda.bonferroni(eda.categorical_tests(df, cat_cols), n_tests)
    num_tests = eda.bonferroni(eda.numeric_tests(df, num_cols), n_tests)
    stats_table = pd.concat([cat_tests, num_tests], ignore_index=True).sort_values("effect_size", key=abs, ascending=False)
    stats_table.to_csv(C.REPORTS / "statistical_tests.csv", index=False)
    print("[stats] top associations:\n", stats_table[["feature", "test", "effect_size", "p_adjusted"]].head(8).to_string(index=False))

    # 3. Split --------------------------------------------------------------
    X = df.drop(columns=[C.TARGET])
    y = df[C.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y,
                                                        random_state=C.RANDOM_STATE)
    print(f"[split] train={len(X_train)} test={len(X_test)} churn_train={y_train.mean():.3f} churn_test={y_test.mean():.3f}")

    # 4. Model comparison (cross-validation on TRAIN only) ------------------
    comparison, fold_scores = modeling.compare_models(X_train, y_train)
    comparison.to_csv(C.REPORTS / "model_comparison_cv.csv", index=False)
    print("[cv]\n", comparison[["model", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "f1_mean"]].to_string(index=False))

    abl = modeling.ablation(X_train, y_train)
    abl.to_csv(C.REPORTS / "feature_engineering_ablation.csv", index=False)
    print("[ablation]\n", abl.to_string(index=False))

    # 5. Tuning ----------------------------------------------------------
    if fast:
        tuned = {}
        for name in ["Logistic Regression", "Gradient Boosting"]:
            est = modeling.pipe(modeling.candidate_models()[name]).fit(X_train, y_train)
            row = comparison[comparison.model == name].iloc[0]
            tuned[name] = {"estimator": est, "cv_roc_auc": float(row.roc_auc_mean), "cv_roc_auc_std": float(row.roc_auc_std), "params": {}}
    else:
        tuned = modeling.tune(X_train, y_train)
    for k, v in tuned.items():
        print(f"[tune] {k}: cv_auc={v['cv_roc_auc']:.4f} params={v['params']}")
    champion_name = modeling.pick_champion(tuned)
    champion = tuned[champion_name]["estimator"]
    print(f"[champion] {champion_name}")

    # 6. Threshold selection on out-of-fold TRAIN predictions --------------
    oof = modeling.oof_proba(champion, X_train, y_train)
    thresholds = modeling.choose_thresholds(y_train.values, oof)
    print(f"[threshold] f1-optimal={thresholds['f1_optimal']} cost-optimal={thresholds['cost_optimal']}")

    # 7. Final, one-time evaluation on the held-out TEST set -------------
    results = {}
    for name, t in tuned.items():
        results[name] = modeling.evaluate(t["estimator"], X_test, y_test, thresholds)
    ev = results[champion_name]
    print(f"[test] {champion_name}: roc_auc={ev['roc_auc']:.4f} pr_auc={ev['pr_auc']:.4f} "
          f"f1@opt={ev['at_f1_optimal']['f1']:.4f} recall@opt={ev['at_f1_optimal']['recall']:.4f}")
    others = [n for n in tuned if n != champion_name]
    mcn = {}
    for o in others:
        mcn[o] = modeling.mcnemar(y_test.values, (ev["_proba"] >= 0.5).astype(int),
                                  (results[o]["_proba"] >= 0.5).astype(int))
    imp = modeling.importance(champion, X_test, y_test)
    modeling.plot_evaluation(ev, champion_name, imp)

    # 8. Export ----------------------------------------------------------
    lr = tuned["Logistic Regression"]["estimator"]
    exported = export.export_pipeline(champion, champion_name, {"thresholds": {
        "default": 0.5, "f1_optimal": thresholds["f1_optimal"], "cost_optimal": thresholds["cost_optimal"]}})
    exported_lr = exported if champion_name == "Logistic Regression" else export.export_pipeline(lr, "Logistic Regression")
    # Mean of every encoded feature over the training set: lets the web app split a
    # logistic-regression logit into exact per-feature contributions vs. an average customer.
    exported_lr["encoded_means"] = [round(float(v), 6) for v in lr.named_steps["prep"].transform(X_train).mean(axis=0)]

    # verify: exported JSON reproduces sklearn probabilities on the test set
    sample = X_test.head(400)
    sk = champion.predict_proba(sample)[:, 1]
    ours = np.array([export.predict_exported(exported, r) for r in sample.to_dict("records")])
    max_err = float(np.abs(sk - ours).max())
    print(f"[export] max |sklearn - exported| over {len(sample)} rows = {max_err:.2e}")
    assert max_err < 1e-4, "exported model does not match sklearn"
    test_vectors = [{"input": {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in r.items()},
                     "expected": float(p)} for r, p in zip(sample.head(50).to_dict("records"), sk[:50])]

    (C.WEB_DATA / "model.json").write_text(json.dumps(exported, separators=(",", ":")))
    (C.WEB_DATA / "explainer.json").write_text(json.dumps(exported_lr, separators=(",", ":")))
    (C.WEB_DATA / "test-vectors.json").write_text(json.dumps(test_vectors))
    # Held-out test predictions (probability + label) so the web app can draw an
    # interactive threshold explorer without shipping the raw test data.
    (C.WEB_DATA / "test-predictions.json").write_text(json.dumps(
        {"proba": [round(float(p), 5) for p in ev["_proba"]], "label": [int(v) for v in y_test.values]}))
    # A small, label-free sample from the test set for the batch-scoring demo
    sample_csv = raw.loc[X_test.index[:60]].drop(columns=[C.TARGET])
    (C.ROOT / "web" / "public").mkdir(parents=True, exist_ok=True)
    sample_csv.to_csv(C.ROOT / "web" / "public" / "sample-customers.csv", index=False)
    import joblib
    joblib.dump(champion, C.MODELS / "champion.joblib")

    # 9. Reports for the dashboard + docs --------------------------------
    dash = eda.dashboard_aggregates(df)
    dash["cleaning"] = clean_log
    dash["statistics"] = to_jsonable(stats_table.to_dict("records"))
    (C.WEB_DATA / "dashboard.json").write_text(json.dumps(to_jsonable(dash)))

    metrics = {
        "dataset": {"rows": len(df), "train_rows": len(X_train), "test_rows": len(X_test),
                    "churn_rate": float(y.mean()), "features_raw": len(C.NUMERIC + C.CATEGORICAL),
                    "features_engineered": len(C.ENGINEERED_NUMERIC + C.ENGINEERED_CATEGORICAL)},
        "cv_comparison": comparison.to_dict("records"),
        "cv_fold_auc": fold_scores,
        "ablation": abl.to_dict("records"),
        "tuned": {k: {"cv_roc_auc": v["cv_roc_auc"], "cv_roc_auc_std": v["cv_roc_auc_std"], "params": v["params"],
                      "test": {kk: vv for kk, vv in results[k].items() if kk in ("roc_auc", "pr_auc", "brier", "at_0.5", "at_f1_optimal")}}
                  for k, v in tuned.items()},
        "champion": champion_name,
        "selection_rule": f"highest CV ROC-AUC; if within {modeling.SIMPLICITY_MARGIN} prefer simpler model",
        "thresholds": {k: v for k, v in thresholds.items()},
        "business_assumptions": {"retention_cost": C.RETENTION_COST, "churn_loss": C.CHURN_LOSS},
        "test": ev,
        "mcnemar_vs_champion": mcn,
        "permutation_importance": imp,
        "export_max_abs_error": max_err,
        "runtime_seconds": time.time() - t0,
    }
    metrics = to_jsonable(metrics)
    (C.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (C.WEB_DATA / "metrics.json").write_text(json.dumps(metrics))
    print(f"[done] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
