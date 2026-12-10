# Methodology & Results

All numbers below are produced by `python ml/run_pipeline.py` (random seed 42) and stored in
`reports/metrics.json`, `reports/*.csv` and `reports/figures/`.

## 1. Problem

Predict which telecom customers are likely to cancel their subscription (churn), understand **why**, and turn
the prediction into a decision: whom should the retention team contact?

## 2. Data

IBM Telco Customer Churn sample: 7,043 customers × 21 columns — demographics (gender, senior citizen,
partner, dependents), account (tenure, contract, billing, payment method, monthly and total charges) and
services (phone, multiple lines, internet type and six add-ons). Target: `Churn` (Yes = 26.5 %).

## 3. Cleaning (`ml/src/churn/data.py`)

| Issue | Decision | Why |
|---|---|---|
| `TotalCharges` stored as text, 11 blank values | Set to 0 | All 11 have `tenure = 0`: they have never been billed. Mean/median imputation would invent charges. |
| `SeniorCitizen` coded 0/1, other flags Yes/No | Recode to Yes/No | Consistent categorical handling |
| 22 rows with identical attributes | Kept | Different customer IDs → genuinely different customers |
| `customerID` | Dropped | Identifier, no predictive meaning |
| Whitespace in strings | Stripped | Prevents duplicate categories |

No other missing values remain. The steps are logged and shown on the web dashboard.

## 4. Feature engineering (`features.py`)

`NumServices` (count of subscribed services), `AvgChargePerMonth` (TotalCharges / tenure),
`ChargeDelta` (current bill − historical average; positive = recent price increase) and `TenureGroup`
(0–12, 13–24, 25–48, 49–72 months). They are row-wise functions, so computing them before the split leaks no
information. Whether they help was **tested, not assumed** (section 7).

## 5. Exploratory & statistical analysis (`eda.py`)

- Categorical vs churn: **chi-square test of independence**, effect size **Cramér's V**.
- Numeric vs churn: **Mann-Whitney U** (distributions are skewed, so a t-test's normality assumption is
  doubtful; Welch's t is reported alongside), effect size **rank-biserial correlation**.
- 23 tests → **Bonferroni correction**.

Strongest associations (effect size): tenure (r = −0.48), Contract (V = 0.41), TenureGroup (0.35), OnlineSecurity
(0.35), TechSupport (0.34), InternetService (0.32), PaymentMethod (0.30), TotalCharges (r = −0.30).
Not significant after correction: `gender`, `PhoneService`, `MultipleLines`, and the engineered `NumServices` and `ChargeDelta`.

Churn rates: month-to-month 42.7 % / one-year 11.3 % / two-year 2.8 %; fiber 41.9 % / DSL 19.0 % / no internet
7.4 %; electronic check 45.3 % vs 15–19 % for other methods; new (0–12 months) month-to-month customers 51 %.

## 6. Modelling (`modeling.py`)

- **Split:** stratified 80/20 (5,634 train / 1,409 test). The test set is touched once, at the end.
- **Pipelines:** `StandardScaler` for numeric + `OneHotEncoder` for categorical inside an sklearn `Pipeline`,
  so preprocessing is re-fitted on each CV training fold (no leakage).
- **Candidates:** majority baseline, Logistic Regression, KNN (k = 25), Decision Tree, Random Forest,
  Gradient Boosting, Histogram Gradient Boosting, RBF-SVM (calibrated).
- **Model comparison:** 5-fold stratified CV; ROC-AUC, PR-AUC, F1, recall, precision, accuracy.

| Model | CV ROC-AUC | CV PR-AUC | F1 @0.5 | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.846 ± 0.011 | 0.663 | 0.594 | 0.806 |
| Gradient Boosting | 0.845 ± 0.013 | 0.658 | 0.581 | 0.802 |
| Random Forest | 0.844 ± 0.009 | 0.659 | 0.569 | 0.802 |
| Hist Gradient Boosting | 0.834 ± 0.008 | 0.634 | 0.572 | 0.795 |
| KNN | 0.834 ± 0.010 | 0.621 | 0.595 | 0.793 |
| Decision Tree | 0.826 ± 0.009 | 0.616 | 0.575 | 0.793 |
| SVM (RBF) | 0.797 ± 0.015 | 0.635 | 0.530 | 0.797 |
| Baseline (majority) | 0.500 | 0.265 | 0.000 | 0.735 |

The baseline's 73.5 % accuracy shows why accuracy is the wrong metric for imbalanced data.

- **Tuning:** `RandomizedSearchCV` (5-fold, ROC-AUC) for the top three.
- **Selection rule (fixed before looking at test data):** highest CV ROC-AUC; if another model is within
  0.005, prefer the simpler one. Tuned CV AUC: GB 0.850, RF 0.848, LR 0.846 → **Logistic Regression**.

## 7. Feature-engineering ablation

| Model | Engineered features | CV ROC-AUC | CV PR-AUC |
|---|---|---|---|
| Logistic Regression | No | 0.846 | 0.661 |
| Logistic Regression | Yes | 0.846 | 0.663 |
| Gradient Boosting | No | 0.848 | 0.668 |
| Gradient Boosting | Yes | 0.845 | 0.658 |

The engineered features do not help. They are kept in the deployed model because they make the
explanations more readable, but the honest conclusion is that the raw features already carry the signal.

## 8. Thresholds and business cost

A probability needs a decision rule. Thresholds were chosen on **out-of-fold training predictions**:

- **F1-optimal:** 0.36
- **Cost-optimal:** 0.19, assuming a retention offer costs $100 and a lost customer $500 (illustrative,
  configurable in `config.py` and interactively on the web page). Because missing a churner is 5× more
  expensive than an unnecessary offer, the cost-optimal threshold is low.

## 9. Final test-set evaluation (champion: Logistic Regression)

| Metric | Value |
|---|---|
| ROC-AUC | 0.842 |
| PR-AUC (baseline 0.265) | 0.638 |
| Brier score | 0.138 |
| @ 0.50 | precision 0.650, recall 0.516, F1 0.575 |
| @ 0.36 (F1-opt.) | precision 0.563, recall 0.703, F1 0.625 — TP 263, FP 204, FN 111, TN 831 |
| @ 0.19 (cost-opt.) | precision 0.465, recall 0.880 |
| Gains | top 10 % → 27.8 % of churners; top 20 % → 50.0 %; top 30 % → 65.8 % |

**McNemar's test** (test set, threshold 0.5) vs tuned Gradient Boosting: p = 0.91; vs Random Forest: p = 0.90.
The more complex models are not significantly better.

**Permutation importance** (drop in ROC-AUC): tenure 0.155, InternetService 0.047, Contract 0.041,
MonthlyCharges 0.015, AvgChargePerMonth 0.015.

The calibration curve lies close to the diagonal, so the probabilities can be read as probabilities.

## 10. Explanations

For logistic regression the log-odds decompose exactly:
`logit(x) = [b + w·x̄] + Σⱼ wⱼ (xⱼ − x̄ⱼ)`, where x̄ is the mean encoded training customer. The web app
shows each original feature's share (summing its one-hot columns). The verification script checks the
contributions add up to the model output (error ≈ 1e-16).

## 11. Limitations

- A single snapshot of a sample dataset: the model predicts churn status, not *when* customers churn
  (survival analysis would be the next step).
- What-if scenarios show associations, not causal effects — an A/B test is needed before acting on them.
- The charge-related features are strongly correlated, so individual coefficients should not be interpreted
  in isolation (this is why the predictor offers no "discount" what-if).
- Business costs are assumptions.
- Demographic attributes are used; a production system should be audited for fairness.

## 12. Reproducibility

Fixed seeds, pinned package versions in `requirements.txt` and `web/package.json`, and a single entry point.
The exported model is checked against sklearn twice: in Python (`run_pipeline.py`, max error 9e-9) and in
TypeScript (`npm run verify-model`, max error 8e-9).
