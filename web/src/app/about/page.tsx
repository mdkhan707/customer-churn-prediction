import metricsJson from "@/data/metrics.json";
import { PageHeader, Section } from "@/components/ui";

const m = metricsJson as unknown as { champion: string; dataset: { rows: number; train_rows: number; test_rows: number } };

const STEPS = [
  ["Data", "IBM Telco Customer Churn (7,043 customers, 21 columns). Downloaded by the pipeline from IBM's public GitHub repository."],
  ["Cleaning", "Whitespace trimmed; 11 blank TotalCharges values (all tenure = 0) set to 0 instead of imputed; SeniorCitizen recoded to Yes/No; target encoded 1/0; ID dropped. Results logged."],
  ["Feature engineering", "Number of subscribed services, average charge per month, current bill vs. historical average, tenure bands. Tested with an ablation study rather than assumed useful."],
  ["Statistical analysis", "Chi-square tests with Cramér's V for categorical features and Mann-Whitney U with rank-biserial r for numeric ones; Bonferroni correction across 23 tests."],
  ["Model training", "Stratified 80/20 split. Seven models (plus a majority baseline) compared with 5-fold stratified CV inside sklearn Pipelines, so scaling/encoding is fitted only on training folds — no leakage."],
  ["Tuning & selection", "RandomizedSearchCV on the top three. Rule fixed in advance: best CV ROC-AUC, but prefer the simpler model if within 0.005."],
  ["Thresholds", "Chosen on out-of-fold training predictions — F1-optimal and cost-optimal (configurable offer cost vs. churn loss) — never on the test set."],
  ["Evaluation", "One-time evaluation on the held-out test set: ROC-AUC, PR-AUC, Brier score, calibration, cumulative gains, confusion matrices, permutation importance, McNemar's test between models."],
  ["Deployment", "The fitted pipeline is exported to JSON (scaler means, one-hot categories, coefficients). TypeScript re-implements the inference; a verification script checks it matches sklearn to < 1e-6. Runs in the browser and in a Vercel serverless API."],
];

export default function About() {
  return (
    <>
      <PageHeader eyebrow="Methodology" title="How this project was built">
        A complete, reproducible data-science workflow — from raw CSV to a deployed, explainable model. Champion: {m.champion}.
      </PageHeader>
      <ol className="space-y-3">
        {STEPS.map(([title, body], i) => (
          <li key={title} className="card flex gap-4">
            <span className="num flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-ink text-sm font-semibold text-white">{i + 1}</span>
            <div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-sm text-muted">{body}</p></div>
          </li>
        ))}
      </ol>

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Section title="Architecture">
          <pre className="overflow-x-auto rounded-lg bg-paper p-4 text-xs leading-relaxed">{`ml/ (Python, scikit-learn)
  run_pipeline.py ──► reports/ (figures, CSV, metrics.json)
         │
         └──► web/src/data/*.json  (model + dashboard data)
                     │
web/ (Next.js on Vercel)
  /            insights dashboard   (static)
  /predict     live scoring         (browser)
  /batch       CSV scoring          (browser)
  /model       evaluation           (static)
  /api/predict REST endpoint        (serverless)`}</pre>
        </Section>
        <Section title="REST API">
          <p className="text-sm text-muted">Score customers programmatically:</p>
          <pre className="mt-3 overflow-x-auto rounded-lg bg-paper p-4 text-xs leading-relaxed">{`curl -X POST https://<your-app>.vercel.app/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{"gender":"Female","SeniorCitizen":"No",
       "Partner":"No","Dependents":"No","tenure":5,
       "PhoneService":"Yes","MultipleLines":"No",
       "InternetService":"Fiber optic", ...}'`}</pre>
          <p className="mt-3 text-sm text-muted">
            <code>GET /api/predict</code> returns a full example payload. Batch: <code>{`{ "customers": [ ... ] }`}</code>.
          </p>
        </Section>
      </div>

      <Section title="Limitations" className="mt-4">
        <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
          <li>Single snapshot of one (sample) telecom dataset — no time dimension, so the model predicts churn status, not time-to-churn.</li>
          <li>What-if scenarios show model associations, not causal effects; validating retention levers needs an A/B test.</li>
          <li>MonthlyCharges, TotalCharges and the engineered charge features are strongly correlated, so their individual coefficients (and price what-ifs) should not be read in isolation; this is why the predictor offers no "discount" lever.</li>
          <li>Business costs in the threshold analysis are illustrative and should be replaced with real figures.</li>
          <li>Demographic features (gender, senior citizen) are kept for analysis; a production system should audit them for fairness.</li>
        </ul>
      </Section>
    </>
  );
}
