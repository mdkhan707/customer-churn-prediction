"""Model training, comparison, tuning and evaluation."""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             make_scorer, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import make_preprocessor

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1", "recall": "recall",
           "precision": make_scorer(precision_score, zero_division=0), "accuracy": "accuracy"}

# If two models are within this ROC-AUC margin in cross-validation, the simpler /
# more interpretable one is preferred (decided before looking at test data).
SIMPLICITY_MARGIN = 0.005
SIMPLICITY_ORDER = ["Logistic Regression", "Decision Tree", "KNN", "Random Forest",
                    "Gradient Boosting", "Hist Gradient Boosting", "SVM (RBF)"]


def cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)


def candidate_models() -> dict:
    rs = C.RANDOM_STATE
    return {
        "Baseline (majority)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "KNN": KNeighborsClassifier(n_neighbors=25),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=rs),
        "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=rs),
        "SVM (RBF)": CalibratedClassifierCV(SVC(random_state=rs), ensemble=False),
    }


def pipe(model, engineered: bool = True) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(engineered)), ("model", model)])


def compare_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    rows, fold_scores = [], {}
    for name, model in candidate_models().items():
        t0 = time.time()
        res = cross_validate(pipe(model), X, y, cv=cv(), scoring=SCORING, n_jobs=-1)
        fold_scores[name] = res["test_roc_auc"].tolist()
        row = {"model": name, "fit_seconds": time.time() - t0}
        for k in SCORING:
            row[f"{k}_mean"] = float(res[f"test_{k}"].mean())
            row[f"{k}_std"] = float(res[f"test_{k}"].std())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True), fold_scores


def ablation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Does feature engineering help? Same models, with and without engineered features."""
    rows = []
    for name in ["Logistic Regression", "Gradient Boosting"]:
        for eng in (False, True):
            model = candidate_models()[name]
            cols = None if eng else [c for c in X.columns if c not in C.ENGINEERED_NUMERIC + C.ENGINEERED_CATEGORICAL]
            Xs = X if eng else X[cols]
            res = cross_validate(pipe(model, engineered=eng), Xs, y, cv=cv(), scoring=["roc_auc", "average_precision"], n_jobs=-1)
            rows.append({"model": name, "engineered_features": eng,
                         "roc_auc_mean": float(res["test_roc_auc"].mean()), "roc_auc_std": float(res["test_roc_auc"].std()),
                         "pr_auc_mean": float(res["test_average_precision"].mean())})
    return pd.DataFrame(rows)


def tune(X: pd.DataFrame, y: pd.Series) -> dict:
    rs = C.RANDOM_STATE
    spaces = {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000, solver="liblinear"),
            {"model__C": loguniform(1e-3, 1e2), "model__l1_ratio": [0.0, 1.0],  # 0 = L2, 1 = L1
             "model__class_weight": [None, "balanced"]}, 30),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=rs),
            {"model__n_estimators": randint(100, 400), "model__learning_rate": loguniform(0.01, 0.2),
             "model__max_depth": randint(2, 5), "model__subsample": uniform(0.6, 0.4),
             "model__min_samples_leaf": randint(5, 60)}, 25),
        "Random Forest": (
            RandomForestClassifier(n_jobs=-1, random_state=rs),
            {"model__n_estimators": randint(200, 500), "model__max_depth": [None, 6, 8, 10, 14],
             "model__min_samples_leaf": randint(1, 20), "model__max_features": ["sqrt", 0.3, 0.5]}, 20),
    }
    out = {}
    for name, (model, space, n_iter) in spaces.items():
        search = RandomizedSearchCV(pipe(model), space, n_iter=n_iter, scoring="roc_auc", cv=cv(),
                                    random_state=rs, n_jobs=-1, refit=True)
        search.fit(X, y)
        best_idx = search.best_index_
        out[name] = {"estimator": search.best_estimator_, "cv_roc_auc": float(search.best_score_),
                     "cv_roc_auc_std": float(search.cv_results_["std_test_score"][best_idx]),
                     "params": {k.replace("model__", ""): (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                                for k, v in search.best_params_.items()}}
    return out


def pick_champion(tuned: dict) -> str:
    best = max(tuned, key=lambda k: tuned[k]["cv_roc_auc"])
    best_score = tuned[best]["cv_roc_auc"]
    close = [k for k in tuned if best_score - tuned[k]["cv_roc_auc"] <= SIMPLICITY_MARGIN]
    return sorted(close, key=SIMPLICITY_ORDER.index)[0]


# ---------------------------------------------------------------- thresholds
def choose_thresholds(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Pick decision thresholds on OUT-OF-FOLD training predictions (never on test)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(y_true, proba >= t) for t in grid]
    costs = []
    for t in grid:
        pred = proba >= t
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        # every flagged customer gets an offer; missed churners are lost revenue
        costs.append((fp + tp) * C.RETENTION_COST + fn * C.CHURN_LOSS)
    return {
        "f1_optimal": float(grid[int(np.argmax(f1s))]),
        "cost_optimal": float(grid[int(np.argmin(costs))]),
        "curve": [{"threshold": float(t), "f1": float(f), "cost": float(c)} for t, f, c in zip(grid, f1s, costs)],
    }


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"threshold": threshold, "accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def evaluate(estimator, X_test, y_test, thresholds: dict) -> dict:
    proba = estimator.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    # Lift / gains: how many churners are captured when contacting the top-k% riskiest customers
    order = np.argsort(-proba)
    captured = np.cumsum(np.asarray(y_test)[order]) / np.asarray(y_test).sum()
    gains = [{"pct_contacted": p, "pct_churners_captured": float(captured[int(np.ceil(p / 100 * len(order))) - 1])}
             for p in range(10, 101, 10)]
    idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 80)).astype(int)
    idx2 = np.linspace(0, len(prec) - 1, min(len(prec), 80)).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
        "at_0.5": metrics_at(y_test, proba, 0.5),
        "at_f1_optimal": metrics_at(y_test, proba, thresholds["f1_optimal"]),
        "at_cost_optimal": metrics_at(y_test, proba, thresholds["cost_optimal"]),
        "roc_curve": [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in idx],
        "pr_curve": [{"recall": float(rec[i]), "precision": float(prec[i])} for i in idx2],
        "calibration": [{"predicted": float(m), "observed": float(f)} for m, f in zip(mean_pred, frac_pos)],
        "gains": gains,
        "_proba": proba,
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar's test: do two classifiers make significantly different errors on the test set?"""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "chi2": float(stat), "p_value": float(stats.chi2.sf(stat, 1))}


def importance(estimator, X_test, y_test) -> list[dict]:
    r = permutation_importance(estimator, X_test, y_test, scoring="roc_auc", n_repeats=15,
                               random_state=C.RANDOM_STATE, n_jobs=-1)
    rows = [{"feature": f, "importance": float(m), "std": float(s)}
            for f, m, s in zip(X_test.columns, r.importances_mean, r.importances_std)]
    return sorted(rows, key=lambda d: -d["importance"])


def oof_proba(estimator, X, y) -> np.ndarray:
    return cross_val_predict(clone(estimator), X, y, cv=cv(), method="predict_proba", n_jobs=-1)[:, 1]


# ------------------------------------------------------------------- figures
def plot_evaluation(ev: dict, name: str, imp: list[dict]) -> None:
    from .eda import _save
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    r = pd.DataFrame(ev["roc_curve"])
    axes[0].plot(r.fpr, r.tpr, c="#E45756", lw=2, label=f"AUC = {ev['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", c="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC - {name}")
    axes[0].legend()
    p = pd.DataFrame(ev["pr_curve"])
    axes[1].plot(p.recall, p.precision, c="#4C78A8", lw=2, label=f"AP = {ev['pr_auc']:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    axes[1].legend()
    cal = pd.DataFrame(ev["calibration"])
    axes[2].plot(cal.predicted, cal.observed, "o-", c="#54A24B")
    axes[2].plot([0, 1], [0, 1], "--", c="grey")
    axes[2].set(xlabel="Predicted probability", ylabel="Observed churn rate", title="Calibration")
    _save(fig, "06_evaluation_curves")

    cm = ev["at_f1_optimal"]["confusion"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    import seaborn as sns
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred: stay", "Pred: churn"], yticklabels=["Actual: stay", "Actual: churn"])
    ax.set_title(f"Confusion matrix (t={ev['at_f1_optimal']['threshold']:.2f})")
    _save(fig, "07_confusion_matrix")

    top = pd.DataFrame(imp[:15])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.feature[::-1], top.importance[::-1], xerr=top["std"][::-1], color="#4C78A8")
    ax.set(xlabel="Drop in ROC-AUC when shuffled", title="Permutation importance (test set)")
    _save(fig, "08_permutation_importance")
