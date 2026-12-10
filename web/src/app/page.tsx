import dashboard from "@/data/dashboard.json";
import { ChurnRateBars, StackedHistogram } from "@/components/charts";
import { money, pct, PageHeader, Section, Stat } from "@/components/ui";
import { pretty } from "@/lib/model";

type Row = { value: string; churn_rate: number; customers: number; churned: number };
type StatRow = { feature: string; test: string; effect_size: number; effect_metric: string; p_adjusted: number };

const d = dashboard as unknown as {
  n_customers: number; churn_rate: number; n_churned: number; avg_monthly_churned: number; avg_monthly_retained: number;
  monthly_revenue_lost: number; median_tenure_churned: number; median_tenure_retained: number;
  by_category: Record<string, Row[]>;
  histograms: Record<string, { bin: string; retained: number; churned: number }[]>;
  tenure_contract: Record<string, string | number>[];
  statistics: StatRow[];
  cleaning: Record<string, number | boolean>;
};

const rate = (col: string, value: string) => d.by_category[col].find((r) => r.value === value)!.churn_rate;
const ratio = (col: string, a: string, b: string) => rate(col, a) / rate(col, b);

function heat(v: number) {
  const a = Math.min(1, v / 0.6);
  return { background: `rgba(216,69,63,${0.08 + a * 0.75})`, color: a > 0.55 ? "white" : "#1c2024" };
}

export default function Home() {
  const contracts = ["Month-to-month", "One year", "Two year"];
  const fmtP = (p: number) => (p < 1e-300 ? "< 1e-300" : p.toExponential(1));
  return (
    <>
      <PageHeader eyebrow="Customer churn analysis" title="Who leaves, and why?">
        Exploratory and statistical analysis of {d.n_customers.toLocaleString()} telecom customers. Every number on this page
        is computed by the Python pipeline in <code className="text-ink">ml/</code> and exported at build time.
      </PageHeader>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Churn rate" value={pct(d.churn_rate)} sub={`${d.n_churned.toLocaleString()} of ${d.n_customers.toLocaleString()} customers`} tone="churn" />
        <Stat label="Monthly revenue lost" value={money(d.monthly_revenue_lost)} sub="sum of churned customers' bills" />
        <Stat label="Median tenure" value={`${d.median_tenure_churned} vs ${d.median_tenure_retained} mo`} sub="churned vs. retained" />
        <Stat label="Avg monthly bill" value={`$${d.avg_monthly_churned.toFixed(0)} vs $${d.avg_monthly_retained.toFixed(0)}`} sub="churned vs. retained" />
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Section title="Churn by contract type" note={`Month-to-month customers churn ${ratio("Contract", "Month-to-month", "Two year").toFixed(0)}x more often than two-year contracts.`}>
          <ChurnRateBars data={d.by_category.Contract} overall={d.churn_rate} height={160} />
        </Section>
        <Section title="Churn by internet service" note="Fiber customers churn the most despite (or because of) the premium price.">
          <ChurnRateBars data={d.by_category.InternetService} overall={d.churn_rate} height={160} />
        </Section>
        <Section title="Churn by payment method" note="Electronic check stands out; automatic payments churn far less.">
          <ChurnRateBars data={d.by_category.PaymentMethod} overall={d.churn_rate} height={200} />
        </Section>
        <Section title="Churn by add-on support services" note={`Without tech support, churn is ${ratio("TechSupport", "No", "Yes").toFixed(1)}x higher; without online security, ${ratio("OnlineSecurity", "No", "Yes").toFixed(1)}x.`}>
          <ChurnRateBars
            data={[
              ...d.by_category.TechSupport.filter((r) => r.value !== "No internet service").map((r) => ({ ...r, value: `Tech support: ${r.value}` })),
              ...d.by_category.OnlineSecurity.filter((r) => r.value !== "No internet service").map((r) => ({ ...r, value: `Online security: ${r.value}` })),
            ]}
            overall={d.churn_rate}
            height={200}
          />
        </Section>
        <Section title="Tenure distribution" note="Churn is concentrated in the first year of the relationship.">
          <StackedHistogram data={d.histograms.tenure} xLabel="Tenure (months)" />
        </Section>
        <Section title="Monthly charges distribution" note="Churners skew towards higher monthly bills ($70–$110).">
          <StackedHistogram data={d.histograms.MonthlyCharges} xLabel="Monthly charges ($)" />
        </Section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-5">
        <Section title="Churn rate: tenure × contract" note="The interaction matters: new month-to-month customers are the highest-risk segment." className="lg:col-span-2">
          <table className="data num">
            <thead>
              <tr>
                <th>Tenure</th>
                {contracts.map((c) => <th key={c}>{c}</th>)}
              </tr>
            </thead>
            <tbody>
              {d.tenure_contract.map((r) => (
                <tr key={String(r.tenure_group)}>
                  <td className="font-medium">{r.tenure_group} mo</td>
                  {contracts.map((c) => (
                    <td key={c}>
                      <span className="inline-block min-w-14 rounded px-2 py-1 text-center" style={heat(Number(r[c]))}>
                        {pct(Number(r[c]), 0)}
                      </span>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Section>

        <Section
          title="Statistical significance of each feature"
          note="Chi-square (categorical, effect = Cramér's V) and Mann-Whitney U (numeric, effect = rank-biserial r). p-values Bonferroni-adjusted for 23 tests."
          className="lg:col-span-3"
        >
          <div className="max-h-[420px] overflow-auto">
            <table className="data num">
              <thead>
                <tr><th>Feature</th><th>Test</th><th>Effect size</th><th>Adj. p</th></tr>
              </thead>
              <tbody>
                {d.statistics.map((s) => (
                  <tr key={s.feature}>
                    <td className="font-medium">{pretty(s.feature)}</td>
                    <td className="text-muted">{s.test}</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <div className="h-2 w-24 rounded bg-line">
                          <div className="h-2 rounded" style={{ width: `${Math.min(100, Math.abs(s.effect_size) * 200)}%`, background: s.effect_size < 0 ? "#3b6ea5" : "#d8453f" }} />
                        </div>
                        {s.effect_size.toFixed(2)}
                      </div>
                    </td>
                    <td className={s.p_adjusted < 0.05 ? "" : "text-muted"}>{fmtP(s.p_adjusted)}{s.p_adjusted >= 0.05 && " (n.s.)"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      </div>

      <Section title="Data cleaning log" className="mt-4">
        <ul className="grid gap-2 text-sm text-muted sm:grid-cols-2">
          <li>Rows loaded: <b className="text-ink">{String(d.cleaning.rows_in)}</b>; rows kept: <b className="text-ink">{String(d.cleaning.rows_out)}</b></li>
          <li>
            Blank <code>TotalCharges</code>: <b className="text-ink">{String(d.cleaning.blank_total_charges)}</b> — all new customers with tenure 0, so set to 0 (not imputed)
          </li>
          <li><code>SeniorCitizen</code> recoded from 0/1 to No/Yes for consistency with the other flags</li>
          <li>Identical attribute rows: <b className="text-ink">{String(d.cleaning.duplicate_rows_ignoring_id)}</b> — kept, since they are different customer IDs</li>
        </ul>
      </Section>
    </>
  );
}
