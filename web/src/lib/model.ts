/**
 * In-browser / serverless inference for the exported scikit-learn pipeline.
 * This mirrors ml/src/churn/features.py (feature engineering) and
 * ml/src/churn/export.py (encoding + model maths) exactly; the
 * `npm run verify-model` script checks it against sklearn's own outputs.
 */
import modelJson from "@/data/model.json";
import explainerJson from "@/data/explainer.json";

export type Customer = {
  gender: "Male" | "Female";
  SeniorCitizen: "Yes" | "No";
  Partner: "Yes" | "No";
  Dependents: "Yes" | "No";
  tenure: number;
  PhoneService: "Yes" | "No";
  MultipleLines: "Yes" | "No" | "No phone service";
  InternetService: "DSL" | "Fiber optic" | "No";
  OnlineSecurity: string;
  OnlineBackup: string;
  DeviceProtection: string;
  TechSupport: string;
  StreamingTV: string;
  StreamingMovies: string;
  Contract: "Month-to-month" | "One year" | "Two year";
  PaperlessBilling: "Yes" | "No";
  PaymentMethod: string;
  MonthlyCharges: number;
  TotalCharges: number;
};

type NumSpec = { name: string; mean: number; scale: number };
type CatSpec = { name: string; categories: string[] };
type Preprocessor = { numeric: NumSpec[]; categorical: CatSpec[]; feature_names: string[] };
type Tree = { left: number[]; right: number[]; feature: number[]; threshold: number[]; value: number[] };

export type ExportedModel = {
  name: string;
  type: "logistic_regression" | "gradient_boosting" | "random_forest";
  preprocessor: Preprocessor;
  coef?: number[];
  intercept?: number;
  init?: number;
  learning_rate?: number;
  trees?: Tree[];
  encoded_means?: number[];
  thresholds?: { default: number; f1_optimal: number; cost_optimal: number };
};

export const MODEL = modelJson as unknown as ExportedModel;
export const EXPLAINER = explainerJson as unknown as ExportedModel;

const SERVICE_COLS = [
  "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
  "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
] as const;

export function tenureGroup(tenure: number): string {
  if (tenure > -1 && tenure <= 12) return "0-12";
  if (tenure > 12 && tenure <= 24) return "13-24";
  if (tenure > 24 && tenure <= 48) return "25-48";
  if (tenure > 48 && tenure <= 72) return "49-72";
  return "nan"; // same as pandas.cut outside the bins -> ignored by the one-hot encoder
}

/** Engineered features, identical to features.add_features in Python. */
export function addFeatures(c: Customer): Record<string, string | number> {
  const services =
    SERVICE_COLS.filter((k) => (c as Record<string, unknown>)[k] === "Yes").length +
    (c.InternetService !== "No" ? 1 : 0);
  const avg = c.tenure > 0 ? c.TotalCharges / Math.max(c.tenure, 1) : c.MonthlyCharges;
  return {
    ...c,
    NumServices: services,
    AvgChargePerMonth: avg,
    ChargeDelta: c.MonthlyCharges - avg,
    TenureGroup: tenureGroup(c.tenure),
  };
}

export function encode(spec: Preprocessor, row: Record<string, string | number>): number[] {
  const x: number[] = spec.numeric.map((n) => (Number(row[n.name]) - n.mean) / n.scale);
  for (const c of spec.categorical) {
    const v = String(row[c.name]);
    for (const cat of c.categories) x.push(v === cat ? 1 : 0);
  }
  return x;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

function walk(t: Tree, x: number[]): number {
  let i = 0;
  // Math.fround: sklearn compares float32(x) with the threshold
  while (t.left[i] !== -1) i = Math.fround(x[t.feature[i]]) <= t.threshold[i] ? t.left[i] : t.right[i];
  return t.value[i];
}

export function predictWith(model: ExportedModel, customer: Customer): number {
  const x = encode(model.preprocessor, addFeatures(customer));
  switch (model.type) {
    case "logistic_regression":
      return sigmoid(model.intercept! + x.reduce((s, v, i) => s + v * model.coef![i], 0));
    case "gradient_boosting":
      return sigmoid(model.init! + model.learning_rate! * model.trees!.reduce((s, t) => s + walk(t, x), 0));
    case "random_forest":
      return model.trees!.reduce((s, t) => s + walk(t, x), 0) / model.trees!.length;
  }
}

export const predict = (c: Customer) => predictWith(MODEL, c);

export type Contribution = { feature: string; value: string; logit: number };

/**
 * Exact additive explanation of the logistic-regression logit:
 *   logit(x) = [intercept + w·mean] + Σ_features w_j (x_j − mean_j)
 * The bracket is the "average customer" baseline; each feature's share is the
 * sum over its encoded columns. Positive => pushes towards churn.
 */
export function explain(customer: Customer): { baseline: number; contributions: Contribution[] } {
  const m = EXPLAINER;
  const row = addFeatures(customer);
  const x = encode(m.preprocessor, row);
  const means = m.encoded_means!;
  const coef = m.coef!;
  const baseline = m.intercept! + coef.reduce((s, w, i) => s + w * means[i], 0);
  const out: Contribution[] = [];
  let i = 0;
  for (const n of m.preprocessor.numeric) {
    out.push({ feature: n.name, value: formatValue(row[n.name]), logit: coef[i] * (x[i] - means[i]) });
    i++;
  }
  for (const c of m.preprocessor.categorical) {
    let s = 0;
    for (let k = 0; k < c.categories.length; k++, i++) s += coef[i] * (x[i] - means[i]);
    out.push({ feature: c.name, value: String(row[c.name]), logit: s });
  }
  return { baseline, contributions: out.sort((a, b) => Math.abs(b.logit) - Math.abs(a.logit)) };
}

function formatValue(v: string | number): string {
  return typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : v;
}

export function riskTier(p: number): { label: string; tone: "low" | "medium" | "high" } {
  if (p >= 0.6) return { label: "High risk", tone: "high" };
  if (p >= 0.3) return { label: "Medium risk", tone: "medium" };
  return { label: "Low risk", tone: "low" };
}

export const FIELD_OPTIONS: Record<string, string[]> = {
  gender: ["Female", "Male"],
  SeniorCitizen: ["No", "Yes"],
  Partner: ["No", "Yes"],
  Dependents: ["No", "Yes"],
  PhoneService: ["No", "Yes"],
  MultipleLines: ["No", "Yes", "No phone service"],
  InternetService: ["DSL", "Fiber optic", "No"],
  OnlineSecurity: ["No", "Yes", "No internet service"],
  OnlineBackup: ["No", "Yes", "No internet service"],
  DeviceProtection: ["No", "Yes", "No internet service"],
  TechSupport: ["No", "Yes", "No internet service"],
  StreamingTV: ["No", "Yes", "No internet service"],
  StreamingMovies: ["No", "Yes", "No internet service"],
  Contract: ["Month-to-month", "One year", "Two year"],
  PaperlessBilling: ["No", "Yes"],
  PaymentMethod: ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
};

export const DEFAULT_CUSTOMER: Customer = {
  gender: "Female", SeniorCitizen: "No", Partner: "No", Dependents: "No", tenure: 5,
  PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic", OnlineSecurity: "No",
  OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No", StreamingTV: "Yes", StreamingMovies: "No",
  Contract: "Month-to-month", PaperlessBilling: "Yes", PaymentMethod: "Electronic check",
  MonthlyCharges: 85.5, TotalCharges: 420.3,
};

/** Validate + coerce an untrusted object (CSV row / API body) into a Customer. */
export function parseCustomer(raw: Record<string, unknown>): { ok: true; value: Customer } | { ok: false; error: string } {
  const out: Record<string, string | number> = {};
  for (const [k, opts] of Object.entries(FIELD_OPTIONS)) {
    let v = raw[k];
    if (k === "SeniorCitizen" && (v === 0 || v === 1 || v === "0" || v === "1")) v = Number(v) === 1 ? "Yes" : "No";
    const s = String(v ?? "").trim();
    if (!opts.includes(s)) return { ok: false, error: `${k} must be one of: ${opts.join(", ")} (got "${s}")` };
    out[k] = s;
  }
  for (const k of ["tenure", "MonthlyCharges", "TotalCharges"]) {
    const s = String(raw[k] ?? "").trim();
    const n = s === "" && k === "TotalCharges" ? 0 : Number(s); // blank TotalCharges = not billed yet (same as training)
    if (!Number.isFinite(n) || n < 0) return { ok: false, error: `${k} must be a non-negative number (got "${s}")` };
    out[k] = n;
  }
  return { ok: true, value: out as unknown as Customer };
}

export const PRETTY: Record<string, string> = {
  tenure: "Tenure (months)", MonthlyCharges: "Monthly charges", TotalCharges: "Total charges",
  NumServices: "Number of services", AvgChargePerMonth: "Avg charge / month", ChargeDelta: "Charge vs. average",
  TenureGroup: "Tenure group", SeniorCitizen: "Senior citizen", PhoneService: "Phone service",
  MultipleLines: "Multiple lines", InternetService: "Internet service", OnlineSecurity: "Online security",
  OnlineBackup: "Online backup", DeviceProtection: "Device protection", TechSupport: "Tech support",
  StreamingTV: "Streaming TV", StreamingMovies: "Streaming movies", PaperlessBilling: "Paperless billing",
  PaymentMethod: "Payment method", gender: "Gender", Partner: "Partner", Dependents: "Dependents", Contract: "Contract",
};
export const pretty = (k: string) => PRETTY[k] ?? k;
