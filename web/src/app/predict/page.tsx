"use client";
import { useMemo, useState } from "react";
import {
  Customer, DEFAULT_CUSTOMER, explain, FIELD_OPTIONS, MODEL, predict, pretty, riskTier,
} from "@/lib/model";
import { PageHeader, pct } from "@/components/ui";

const GROUPS: { title: string; fields: (keyof Customer)[] }[] = [
  { title: "Account", fields: ["tenure", "Contract", "PaymentMethod", "PaperlessBilling", "MonthlyCharges", "TotalCharges"] },
  { title: "Services", fields: ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] },
  { title: "Demographics", fields: ["gender", "SeniorCitizen", "Partner", "Dependents"] },
];

const PRESETS: { name: string; c: Customer }[] = [
  { name: "New fiber customer", c: DEFAULT_CUSTOMER },
  {
    name: "Loyal two-year customer",
    c: { ...DEFAULT_CUSTOMER, tenure: 60, Contract: "Two year", PaymentMethod: "Credit card (automatic)", InternetService: "DSL",
      OnlineSecurity: "Yes", TechSupport: "Yes", OnlineBackup: "Yes", StreamingTV: "No", MonthlyCharges: 65.2, TotalCharges: 3890.5, Partner: "Yes", Dependents: "Yes", PaperlessBilling: "No" },
  },
  {
    name: "Phone-only customer",
    c: { ...DEFAULT_CUSTOMER, tenure: 24, InternetService: "No", OnlineSecurity: "No internet service", OnlineBackup: "No internet service",
      DeviceProtection: "No internet service", TechSupport: "No internet service", StreamingTV: "No internet service",
      StreamingMovies: "No internet service", Contract: "One year", PaymentMethod: "Mailed check", MonthlyCharges: 20.1, TotalCharges: 480.4 },
  },
];

const NO_INTERNET_DEPENDENT = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] as const;

function normalise(c: Customer): Customer {
  const n = { ...c } as Record<string, string | number>;
  for (const k of NO_INTERNET_DEPENDENT) {
    if (c.InternetService === "No") n[k] = "No internet service";
    else if (n[k] === "No internet service") n[k] = "No";
  }
  if (c.PhoneService === "No") n.MultipleLines = "No phone service";
  else if (n.MultipleLines === "No phone service") n.MultipleLines = "No";
  return n as unknown as Customer;
}

function whatIfs(c: Customer) {
  const base = predict(c);
  const options: { label: string; change: Partial<Customer>; applies: boolean }[] = [
    { label: "Move to a one-year contract", change: { Contract: "One year" }, applies: c.Contract === "Month-to-month" },
    { label: "Move to a two-year contract", change: { Contract: "Two year" }, applies: c.Contract !== "Two year" },
    { label: "Switch to automatic card payment", change: { PaymentMethod: "Credit card (automatic)" }, applies: !c.PaymentMethod.includes("automatic") },
    { label: "Add tech support", change: { TechSupport: "Yes" }, applies: c.InternetService !== "No" && c.TechSupport === "No" },
    { label: "Add online security", change: { OnlineSecurity: "Yes" }, applies: c.InternetService !== "No" && c.OnlineSecurity === "No" },
  ];
  return options
    .filter((o) => o.applies)
    .map((o) => ({ ...o, p: predict({ ...c, ...o.change }), delta: predict({ ...c, ...o.change }) - base }))
    .sort((a, b) => a.delta - b.delta);
}

export default function PredictPage() {
  const [c, setC] = useState<Customer>(DEFAULT_CUSTOMER);
  const [thresholdKey, setThresholdKey] = useState<"default" | "f1_optimal" | "cost_optimal">("f1_optimal");
  const th = MODEL.thresholds![thresholdKey];

  const p = useMemo(() => predict(c), [c]);
  const tier = riskTier(p);
  const expl = useMemo(() => explain(c), [c]);
  const scenarios = useMemo(() => whatIfs(c), [c]);
  const maxAbs = Math.max(...expl.contributions.map((x) => Math.abs(x.logit)), 0.01);

  const set = (k: keyof Customer, v: string) =>
    setC((prev) => normalise({ ...prev, [k]: ["tenure", "MonthlyCharges", "TotalCharges"].includes(k) ? Number(v) : v } as Customer));

  const toneClass = tier.tone === "high" ? "text-churn" : tier.tone === "medium" ? "text-warn" : "text-ok";

  return (
    <>
      <PageHeader eyebrow="Interactive predictor" title="Score a customer's churn risk">
        Change any attribute and the {MODEL.name.toLowerCase()} model re-scores instantly in your browser. The explanation
        decomposes the prediction into exact per-feature contributions relative to an average customer.
      </PageHeader>

      <div className="mb-4 flex flex-wrap gap-2">
        {PRESETS.map((pr) => (
          <button key={pr.name} className="btn-ghost" onClick={() => setC(pr.c)}>{pr.name}</button>
        ))}
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <div className="space-y-4 lg:col-span-3">
          {GROUPS.map((g) => (
            <div key={g.title} className="card">
              <h2 className="mb-3 font-semibold">{g.title}</h2>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {g.fields.map((f) => (
                  <label key={f} className="block text-sm">
                    <span className="mb-1 block text-muted">{pretty(f)}</span>
                    {FIELD_OPTIONS[f] ? (
                      <select value={String(c[f])} onChange={(e) => set(f, e.target.value)}>
                        {FIELD_OPTIONS[f].map((o) => <option key={o}>{o}</option>)}
                      </select>
                    ) : (
                      <input type="number" min={0} max={f === "tenure" ? 72 : undefined} step={f === "tenure" ? 1 : 0.05}
                        value={c[f] as number} onChange={(e) => set(f, e.target.value)} />
                    )}
                  </label>
                ))}
              </div>
            </div>
          ))}
        </div>

        <div className="space-y-4 lg:col-span-2">
          <div className="card lg:sticky lg:top-20">
            <p className="label">Churn probability</p>
            <div className="mt-2 flex items-end gap-3">
              <span className={`num text-5xl font-semibold tracking-tight ${toneClass}`}>{pct(p)}</span>
              <span className={`mb-2 rounded-full px-2.5 py-0.5 text-xs font-medium ${tier.tone === "high" ? "bg-churn-soft text-churn" : tier.tone === "medium" ? "bg-amber-50 text-warn" : "bg-emerald-50 text-ok"}`}>
                {tier.label}
              </span>
            </div>
            <div className="relative mt-4 h-3 rounded-full bg-gradient-to-r from-emerald-200 via-amber-200 to-red-300">
              <div className="absolute -top-1 h-5 w-1 rounded bg-ink" style={{ left: `calc(${p * 100}% - 2px)` }} />
              <div className="absolute -top-2 h-7 w-px bg-ink/40" style={{ left: `${th * 100}%` }} title="decision threshold" />
            </div>
            <div className="mt-4 flex items-center justify-between gap-3 text-sm">
              <span className="text-muted">Decision threshold</span>
              <select className="max-w-52" value={thresholdKey} onChange={(e) => setThresholdKey(e.target.value as typeof thresholdKey)}>
                <option value="f1_optimal">F1-optimal ({MODEL.thresholds!.f1_optimal})</option>
                <option value="cost_optimal">Cost-optimal ({MODEL.thresholds!.cost_optimal})</option>
                <option value="default">Default (0.5)</option>
              </select>
            </div>
            <p className={`mt-3 rounded-lg p-3 text-sm ${p >= th ? "bg-churn-soft text-churn" : "bg-stay-soft text-stay"}`}>
              {p >= th ? "Flag for retention outreach." : "No action needed at this threshold."}
            </p>
          </div>

          <div className="card">
            <h2 className="font-semibold">Why this score?</h2>
            <p className="mt-1 text-xs text-muted">Log-odds contribution vs. an average customer (red pushes towards churn).</p>
            <ul className="mt-3 space-y-1.5">
              {expl.contributions.slice(0, 9).map((x) => (
                <li key={x.feature} className="grid grid-cols-[1fr_120px] items-center gap-2 text-sm">
                  <span className="truncate"><span className="text-ink">{pretty(x.feature)}</span> <span className="text-muted">= {x.value}</span></span>
                  <div className="relative h-4">
                    <div className="absolute left-1/2 top-0 h-4 w-px bg-line" />
                    <div className="absolute top-0.5 h-3 rounded" style={{
                      background: x.logit > 0 ? "#d8453f" : "#3b6ea5",
                      width: `${(Math.abs(x.logit) / maxAbs) * 50}%`,
                      left: x.logit > 0 ? "50%" : `${50 - (Math.abs(x.logit) / maxAbs) * 50}%`,
                    }} />
                  </div>
                </li>
              ))}
            </ul>
          </div>

          <div className="card">
            <h2 className="font-semibold">What-if: retention levers</h2>
            <p className="mt-1 text-xs text-muted">Re-scores the same customer with one change applied. Associations, not guaranteed causal effects.</p>
            <ul className="mt-3 divide-y divide-line text-sm">
              {scenarios.map((s) => (
                <li key={s.label} className="flex items-center justify-between py-2">
                  <span>{s.label}</span>
                  <span className="num">
                    {pct(s.p)}{" "}
                    <span className={s.delta < 0 ? "text-ok" : "text-churn"}>({s.delta < 0 ? "" : "+"}{(s.delta * 100).toFixed(1)} pts)</span>
                  </span>
                </li>
              ))}
              {scenarios.length === 0 && <li className="py-2 text-muted">No obvious levers for this profile.</li>}
            </ul>
          </div>
        </div>
      </div>
    </>
  );
}
