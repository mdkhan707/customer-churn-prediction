# REST API

Base URL: `https://<your-project>.vercel.app/api/predict`

## `GET /api/predict`

Returns usage information, the model name, thresholds and a complete example payload.

## `POST /api/predict` — one customer

```bash
curl -X POST https://<your-project>.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5, "TotalCharges": 420.3
  }'
```

Response:

```json
{
  "model": "Logistic Regression",
  "threshold": 0.36,
  "index": 0,
  "customerID": null,
  "churn_probability": 0.7184,
  "risk_tier": "High risk",
  "flag_for_retention": true,
  "top_factors": [
    { "feature": "tenure", "value": "5", "direction": "increases risk", "log_odds": 1.293 },
    { "feature": "InternetService", "value": "Fiber optic", "direction": "increases risk", "log_odds": 0.721 },
    { "feature": "Contract", "value": "Month-to-month", "direction": "increases risk", "log_odds": 0.503 }
  ]
}
```

## `POST /api/predict` — batch

Send `{ "customers": [ {...}, {...} ] }` (1–1000 items). Each result has `index`, `customerID` (echoed if
provided), `churn_probability`, `risk_tier`, `flag_for_retention` — or `error` for an invalid row.

## Field rules

| Field | Allowed values |
|---|---|
| `gender` | Female, Male |
| `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | Yes, No (`SeniorCitizen` also accepts 0/1) |
| `MultipleLines` | Yes, No, No phone service |
| `InternetService` | DSL, Fiber optic, No |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Yes, No, No internet service |
| `Contract` | Month-to-month, One year, Two year |
| `PaymentMethod` | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `tenure`, `MonthlyCharges`, `TotalCharges` | non-negative numbers (blank `TotalCharges` = 0) |

Invalid input returns HTTP 400 (malformed JSON or batch size) or a per-row `error` message.
