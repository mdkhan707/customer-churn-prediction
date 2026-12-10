"""Export a fitted sklearn pipeline to a small JSON file that the web app can run
in the browser (and in a Vercel serverless function) without Python.

Supported models: LogisticRegression, GradientBoostingClassifier, RandomForestClassifier.
The exported model is verified against sklearn's own predictions in run_pipeline.py
and again in the web app's unit test (web/scripts/verify-model.mjs).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _r(x, nd=6):
    return [round(float(v), nd) for v in x]


def _preprocessor_spec(prep) -> dict:
    num_name, num_tf, num_cols = prep.transformers_[0]
    cat_name, cat_tf, cat_cols = prep.transformers_[1]
    spec = {"numeric": [], "categorical": []}
    for i, col in enumerate(num_cols):
        if hasattr(num_tf, "mean_"):
            spec["numeric"].append({"name": col, "mean": float(num_tf.mean_[i]), "scale": float(num_tf.scale_[i])})
        else:
            spec["numeric"].append({"name": col, "mean": 0.0, "scale": 1.0})
    for col, cats in zip(cat_cols, cat_tf.categories_):
        spec["categorical"].append({"name": col, "categories": [str(c) for c in cats]})
    spec["feature_names"] = [str(f) for f in prep.get_feature_names_out()]
    return spec


def _tree(t, value_fn) -> dict:
    tr = t.tree_
    return {"left": tr.children_left.tolist(), "right": tr.children_right.tolist(),
            "feature": tr.feature.tolist(),
            # thresholds kept at full precision: sklearn compares float32(x) <= threshold, so rounding could flip splits
            "threshold": [float(v) for v in tr.threshold], "value": _r(value_fn(tr), 8)}


def export_pipeline(pipeline: Pipeline, name: str, extra: dict | None = None) -> dict:
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    out = {"name": name, "preprocessor": _preprocessor_spec(prep), **(extra or {})}
    if isinstance(model, LogisticRegression):
        out["type"] = "logistic_regression"
        out["intercept"] = float(model.intercept_[0])
        out["coef"] = _r(model.coef_[0], 8)
    elif isinstance(model, GradientBoostingClassifier):
        out["type"] = "gradient_boosting"
        prior = model.init_.class_prior_[1]
        out["init"] = float(np.log(prior / (1 - prior)))
        out["learning_rate"] = float(model.learning_rate)
        out["trees"] = [_tree(est[0], lambda tr: tr.value[:, 0, 0]) for est in model.estimators_]
    elif isinstance(model, RandomForestClassifier):
        out["type"] = "random_forest"
        # leaf value = fraction of class-1 samples (sklearn >=1.4 stores normalised values)
        out["trees"] = [_tree(est, lambda tr: tr.value[:, 0, 1] / tr.value[:, 0, :].sum(axis=1)) for est in model.estimators_]
    else:
        raise TypeError(f"Unsupported model for export: {type(model).__name__}")
    return out


# ------------------------------------------------- reference implementation
def _encode(spec: dict, row: dict) -> np.ndarray:
    x = [(float(row[n["name"]]) - n["mean"]) / n["scale"] for n in spec["numeric"]]
    for c in spec["categorical"]:
        x += [1.0 if str(row[c["name"]]) == cat else 0.0 for cat in c["categories"]]
    return np.array(x)


def _walk(tree: dict, x: np.ndarray) -> float:
    i = 0
    while tree["left"][i] != -1:
        # sklearn casts inputs to float32 before comparing with the (float64) threshold
        i = tree["left"][i] if np.float32(x[tree["feature"][i]]) <= tree["threshold"][i] else tree["right"][i]
    return tree["value"][i]


def predict_exported(exported: dict, row: dict) -> float:
    """Pure-python re-implementation of the browser inference code, used to verify the export."""
    x = _encode(exported["preprocessor"], row)
    t = exported["type"]
    if t == "logistic_regression":
        z = exported["intercept"] + float(np.dot(exported["coef"], x))
        return 1 / (1 + np.exp(-z))
    if t == "gradient_boosting":
        z = exported["init"] + exported["learning_rate"] * sum(_walk(tr, x) for tr in exported["trees"])
        return 1 / (1 + np.exp(-z))
    if t == "random_forest":
        return float(np.mean([_walk(tr, x) for tr in exported["trees"]]))
    raise ValueError(t)
