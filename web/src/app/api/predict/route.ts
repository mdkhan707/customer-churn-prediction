import { NextResponse } from "next/server";
import { explain, MODEL, parseCustomer, predict, riskTier } from "@/lib/model";

export const runtime = "nodejs";

/**
 * POST /api/predict
 * Body: a single customer object, or { customers: [...] } (max 1000).
 * Returns churn probability, risk tier, decision at the F1-optimal threshold and
 * (for single requests) the top contributing features.
 */
export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "Body must be valid JSON" }, { status: 400 });
  }
  const batch = Array.isArray((body as { customers?: unknown })?.customers);
  const items = (batch ? (body as { customers: unknown[] }).customers : [body]) as Record<string, unknown>[];
  if (items.length === 0 || items.length > 1000) {
    return NextResponse.json({ error: "Send between 1 and 1000 customers" }, { status: 400 });
  }
  const threshold = MODEL.thresholds!.f1_optimal;
  const results = items.map((raw, i) => {
    const parsed = parseCustomer(raw ?? {});
    if (!parsed.ok) return { index: i, error: parsed.error };
    const p = predict(parsed.value);
    const out: Record<string, unknown> = {
      index: i,
      customerID: raw.customerID ?? null,
      churn_probability: Number(p.toFixed(4)),
      risk_tier: riskTier(p).label,
      flag_for_retention: p >= threshold,
    };
    if (!batch) {
      out.top_factors = explain(parsed.value).contributions.slice(0, 5).map((c) => ({
        feature: c.feature, value: c.value, direction: c.logit > 0 ? "increases risk" : "decreases risk", log_odds: Number(c.logit.toFixed(3)),
      }));
    }
    return out;
  });
  return NextResponse.json({ model: MODEL.name, threshold, results: batch ? results : undefined, ...(batch ? {} : results[0]) });
}

export async function GET() {
  return NextResponse.json({
    usage: "POST a customer JSON object (Telco columns) or { customers: [...] }",
    model: MODEL.name,
    thresholds: MODEL.thresholds,
    example: {
      gender: "Female", SeniorCitizen: "No", Partner: "No", Dependents: "No", tenure: 5, PhoneService: "Yes",
      MultipleLines: "No", InternetService: "Fiber optic", OnlineSecurity: "No", OnlineBackup: "No", DeviceProtection: "No",
      TechSupport: "No", StreamingTV: "Yes", StreamingMovies: "No", Contract: "Month-to-month", PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check", MonthlyCharges: 85.5, TotalCharges: 420.3,
    },
  });
}
