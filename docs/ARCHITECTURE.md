# Architecture

```
                 ┌──────────────────────── Python (offline) ────────────────────────┐
 Telco CSV ───►  │ data.py → features.py → eda.py → modeling.py → export.py           │
                 └───────────────┬───────────────────────────────┬──────────────────┘
                                 │ reports/ (PNG, CSV, JSON)     │ web/src/data/*.json
                                 ▼                               ▼
                         docs, notebook          ┌──────── Next.js on Vercel ────────┐
                                                 │ static pages (Insights, Model)    │
                                                 │ client pages (Predict, Batch)     │
                                                 │   └─ lib/model.ts (inference)     │
                                                 │ /api/predict (Node serverless)    │
                                                 └───────────────────────────────────┘
```

## Why no Python server?

scikit-learn plus its dependencies exceed the size limits of serverless functions, and a dedicated server
adds cost and latency. Logistic regression (and the tree ensembles, which `export.py` also supports) can be
written down as numbers, so the fitted pipeline is exported to JSON:

| JSON field | Meaning |
|---|---|
| `preprocessor.numeric[]` | `{name, mean, scale}` from `StandardScaler` |
| `preprocessor.categorical[]` | `{name, categories}` from `OneHotEncoder` (order matters) |
| `coef`, `intercept` | logistic-regression weights in encoded-feature order |
| `trees[]`, `init`, `learning_rate` | for gradient boosting / random forest exports |
| `encoded_means` | training means of encoded features (for explanations) |
| `thresholds` | default, F1-optimal and cost-optimal decision thresholds |

`web/src/lib/model.ts` reproduces feature engineering, encoding and the model maths. Two checks guard the
port: `export.predict_exported` (Python) and `scripts/verify-model.mjs` (TypeScript) both compare against
`predict_proba` on held-out customers.

## Data files generated for the web app

| File | Used by |
|---|---|
| `model.json` | champion model (Predict, Batch, API) |
| `explainer.json` | logistic regression used for explanations (same as champion here) |
| `dashboard.json` | Insights page aggregates + statistical tests |
| `metrics.json` | Model performance page |
| `test-predictions.json` | test-set probabilities + labels for the threshold explorer |
| `test-vectors.json` | parity test fixtures |
| `public/sample-customers.csv` | 60 label-free test customers for the batch demo |

## Privacy

Uploaded CSV files are parsed and scored in the browser; nothing is sent to a server. Only the optional
REST API receives data, and it stores nothing.
