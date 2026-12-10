# ChurnScope — Customer Churn Prediction & Analysis

End-to-end data-science project on the IBM Telco Customer Churn dataset: data cleaning, exploratory and
statistical analysis, comparison of 7 machine-learning models, threshold optimisation for a business cost,
and an interactive web app (deployed on Vercel) that scores customers **in the browser** and explains every
prediction.

**Live demo:** `https://<your-project>.vercel.app` *(replace after deploying — see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md))*

![Insights dashboard](docs/screenshots/churn_home.png)

## Highlights

| | |
|---|---|
| Dataset | 7,043 customers, 19 features, 26.5 % churn |
| Statistical analysis | Chi-square + Cramér's V, Mann-Whitney U + rank-biserial r, Bonferroni correction (23 tests) |
| Models compared | Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, Hist. Gradient Boosting, SVM (+ majority baseline) |
| Validation | Stratified 80/20 split, 5-fold stratified CV inside sklearn Pipelines (no leakage), randomized hyper-parameter search |
| Champion | **Logistic Regression** — test ROC-AUC **0.842**, PR-AUC **0.638**, Brier 0.138 |
| At the F1-optimal threshold (0.36) | Recall **70.3 %**, precision 56.3 %, F1 0.625 |
| Business view | Contacting the riskiest 20 % of customers reaches **50 %** of all churners (2.5× lift) |
| Model comparison | Tuned Gradient Boosting (0.846) and Random Forest (0.845) are **not** significantly better (McNemar p ≈ 0.9), so the interpretable model was chosen |
| Deployment | Model exported to JSON and re-implemented in TypeScript; parity with sklearn verified to < 1e-8 |

### Key findings

- **Contract type is the strongest lever:** month-to-month customers churn at 42.7 % vs 11.3 % (one-year) and 2.8 % (two-year).
- **The first year is critical:** new month-to-month customers (0–12 months) churn at 51 %.
- **Fiber-optic** customers churn at 41.9 % vs 19.0 % for DSL, despite paying more.
- **Electronic-check** payers churn at 45.3 %; customers on automatic payments churn at 15–17 %.
- Customers without **tech support** or **online security** churn 2.7–2.9× more than those who have them.
- Feature engineering (service counts, charge ratios, tenure bands) did **not** improve the models in an ablation — the signal sits in a few strong raw features.

## The web app

| Page | What it does |
|---|---|
| **Insights** | KPI tiles, churn drivers, distributions, tenure × contract heat-map, significance table, cleaning log |
| **Predict** | Form for one customer → live probability, risk tier, threshold choice, exact per-feature explanation, what-if retention levers |
| **Batch scoring** | Upload a CSV → every customer scored and ranked in the browser, download the scored file |
| **Model performance** | CV comparison, tuning results, McNemar tests, ROC / PR / calibration / gains curves, permutation importance, interactive threshold + cost explorer |
| **Methodology** | Pipeline, architecture, REST API, limitations |
| **`/api/predict`** | REST endpoint (Vercel serverless function) — single or batch scoring |

| Predict | Model performance |
|---|---|
| ![](docs/screenshots/churn_predict.png) | ![](docs/screenshots/churn_model.png) |

## Tech stack

**Python** (pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn) · **TypeScript**, **Next.js 16**, React 19,
Tailwind CSS 4, Recharts, PapaParse · **Vercel**

## Repository structure

```
customer-churn-prediction/
├── data/raw/Telco-Customer-Churn.csv   # IBM sample dataset (Apache-2.0)
├── ml/
│   ├── run_pipeline.py                 # one command: data → EDA → stats → models → export
│   ├── src/churn/
│   │   ├── config.py                   # paths, column groups, business assumptions
│   │   ├── data.py                     # download + cleaning (with a cleaning log)
│   │   ├── features.py                 # feature engineering + preprocessing pipeline
│   │   ├── eda.py                      # figures, statistical tests, dashboard aggregates
│   │   ├── modeling.py                 # CV comparison, tuning, thresholds, evaluation
│   │   └── export.py                   # sklearn pipeline → JSON (+ reference implementation)
│   ├── notebooks/churn_analysis.ipynb  # executed walkthrough notebook
│   └── tests/test_pipeline.py          # pytest unit tests
├── reports/                            # generated: figures/, metrics.json, CSV tables
├── web/                                # Next.js app (deployed to Vercel)
│   ├── src/app/                        # pages + api/predict route
│   ├── src/lib/model.ts                # inference + explanations in TypeScript
│   ├── src/data/                       # generated JSON (model, dashboard, metrics)
│   └── scripts/verify-model.mjs        # checks TS predictions == sklearn predictions
└── docs/                               # methodology, architecture, API, deployment
```

## Run it locally

**1. Machine-learning pipeline** (Python 3.10+)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ml/run_pipeline.py          # ~5 min; use --fast to skip hyper-parameter search
pytest ml/tests                    # optional
```

This regenerates `reports/` and the JSON files in `web/src/data/`.

**2. Web app** (Node.js 20+)

```bash
cd web
npm install
npm run verify-model   # TypeScript vs sklearn parity check
npm run dev            # http://localhost:3000
```

## Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — full write-up: cleaning, statistics, modelling, evaluation, results, limitations
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how the Python model gets into the browser
- [docs/API.md](docs/API.md) — REST API reference
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — GitHub + Vercel step by step

## Author

**Ismail Saleem** — [github.com/ismail-ilm66](https://github.com/ismail-ilm66)

Dataset: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache License 2.0). Code: MIT License.
