"""Exploratory data analysis: figures, statistical tests and dashboard aggregates."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config as C

PALETTE = {0: "#4C78A8", 1: "#E45756"}
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name: str) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"{name}.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------- stats
def cramers_v(confusion: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(confusion, correction=False)[0]
    n = confusion.sum()
    r, k = confusion.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def categorical_tests(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Chi-square test of independence between each categorical feature and churn,
    with Cramér's V as an effect size."""
    rows = []
    for col in cols:
        table = pd.crosstab(df[col], df[C.TARGET])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        rows.append({"feature": col, "test": "chi-square", "statistic": chi2, "dof": dof,
                     "p_value": p, "effect_size": cramers_v(table.values), "effect_metric": "Cramer's V"})
    return pd.DataFrame(rows)


def numeric_tests(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mann-Whitney U test (distributions are skewed, so a non-parametric test is
    used instead of a t-test) with the rank-biserial correlation as effect size.
    Welch's t-test is reported alongside for reference."""
    rows = []
    for col in cols:
        a = df.loc[df[C.TARGET] == 1, col]
        b = df.loc[df[C.TARGET] == 0, col]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rbc = 1 - 2 * u / (len(a) * len(b))
        t, pt = stats.ttest_ind(a, b, equal_var=False)
        rows.append({"feature": col, "test": "Mann-Whitney U", "statistic": u, "p_value": p,
                     "effect_size": -rbc, "effect_metric": "rank-biserial r",
                     "mean_churned": a.mean(), "mean_retained": b.mean(),
                     "median_churned": a.median(), "median_retained": b.median(),
                     "welch_t": t, "welch_p": pt})
    return pd.DataFrame(rows)


def bonferroni(df: pd.DataFrame, n_tests: int) -> pd.DataFrame:
    df = df.copy()
    df["p_adjusted"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["significant_0.05"] = df["p_adjusted"] < 0.05
    return df


# ------------------------------------------------------------------- figures
def make_figures(df: pd.DataFrame) -> None:
    # 1. Target balance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[C.TARGET].value_counts().sort_index()
    ax.bar(["Retained", "Churned"], counts.values, color=[PALETTE[0], PALETTE[1]])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 60, f"{v} ({v / len(df):.1%})", ha="center")
    ax.set_title("Class balance")
    ax.set_ylabel("Customers")
    _save(fig, "01_class_balance")

    # 2. Numeric distributions by churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, C.NUMERIC):
        sns.histplot(data=df, x=col, hue=C.TARGET, bins=30, stat="density", common_norm=False,
                     palette=PALETTE, alpha=0.5, ax=ax, element="step")
        ax.set_title(f"{col} by churn")
    _save(fig, "02_numeric_distributions")

    # 3. Churn rate by key categorical features
    key = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), key):
        rate = df.groupby(col)[C.TARGET].mean().sort_values(ascending=False)
        sns.barplot(x=rate.values, y=rate.index, ax=ax, color=PALETTE[1])
        ax.axvline(df[C.TARGET].mean(), ls="--", c="grey")
        ax.set_xlabel("Churn rate")
        ax.set_ylabel("")
        ax.set_title(col)
    _save(fig, "03_churn_rate_by_category")

    # 4. Tenure group x contract heatmap
    pivot = df.pivot_table(index="TenureGroup", columns="Contract", values=C.TARGET, aggfunc="mean")
    pivot = pivot.reindex(C.TENURE_LABELS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".0%", cmap="Reds", ax=ax)
    ax.set_title("Churn rate: tenure group x contract")
    _save(fig, "04_tenure_contract_heatmap")

    # 5. Correlation of numeric (incl. engineered) features
    num = C.NUMERIC + C.ENGINEERED_NUMERIC + [C.TARGET]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df[num].corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Spearman correlation")
    _save(fig, "05_correlation")


# ---------------------------------------------------------- dashboard export
def dashboard_aggregates(df: pd.DataFrame) -> dict:
    out: dict = {
        "n_customers": int(len(df)),
        "churn_rate": float(df[C.TARGET].mean()),
        "n_churned": int(df[C.TARGET].sum()),
        "avg_monthly_churned": float(df.loc[df[C.TARGET] == 1, "MonthlyCharges"].mean()),
        "avg_monthly_retained": float(df.loc[df[C.TARGET] == 0, "MonthlyCharges"].mean()),
        "monthly_revenue_lost": float(df.loc[df[C.TARGET] == 1, "MonthlyCharges"].sum()),
        "median_tenure_churned": float(df.loc[df[C.TARGET] == 1, "tenure"].median()),
        "median_tenure_retained": float(df.loc[df[C.TARGET] == 0, "tenure"].median()),
    }
    by_cat = {}
    for col in C.CATEGORICAL + C.ENGINEERED_CATEGORICAL:
        g = df.groupby(col)[C.TARGET].agg(["mean", "count", "sum"]).reset_index()
        by_cat[col] = [{"value": str(r[col]), "churn_rate": float(r["mean"]), "customers": int(r["count"]),
                        "churned": int(r["sum"])} for _, r in g.iterrows()]
    out["by_category"] = by_cat

    hist = {}
    for col, bins in [("tenure", np.arange(0, 73, 6)), ("MonthlyCharges", np.arange(15, 126, 10))]:
        assert df[col].min() >= bins[0] and df[col].max() <= bins[-1], f"bins do not cover {col}"
        rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            last = hi == bins[-1]  # final bin is closed on the right so the maximum is counted
            m = (df[col] >= lo) & ((df[col] <= hi) if last else (df[col] < hi))
            rows.append({"bin": f"{int(lo)}-{int(hi)}", "retained": int((m & (df[C.TARGET] == 0)).sum()),
                         "churned": int((m & (df[C.TARGET] == 1)).sum())})
        hist[col] = rows
    out["histograms"] = hist

    pivot = df.pivot_table(index="TenureGroup", columns="Contract", values=C.TARGET, aggfunc="mean")
    out["tenure_contract"] = [{"tenure_group": tg, **{c: float(pivot.loc[tg, c]) for c in pivot.columns}}
                              for tg in C.TENURE_LABELS]
    return out
