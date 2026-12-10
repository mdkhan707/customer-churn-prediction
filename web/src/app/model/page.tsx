import metricsJson from "@/data/metrics.json";
import { CalibrationChart, CurveChart, GainsChart, HBar, STAY } from "@/components/charts";
import ThresholdExplorer from "@/components/ThresholdExplorer";
import { PageHeader, pct, Section, Stat } from "@/components/ui";
import { pretty } from "@/lib/model";

type CvRow = Record<string, number | string>;
type Metrics = {
  dataset: { rows: number; train_rows: number; test_rows: number; churn_rate: number };
  cv_comparison: CvRow[];
  ablation: { model: string; engineered_features: boolean; roc_auc_mean: number; roc_auc_std: number; pr_auc_mean: number }[];
  tuned: Record<string, { cv_roc_auc: number; cv_roc_auc_std: number; params: Record<string, unknown>; test: { roc_auc: number; pr_auc: number; brier: number; at_f1_optimal: { f1: number; recall: number; precision: number } } }>;
  champion: string;
  selection_rule: string;
  thresholds: { f1_optimal: number; cost_optimal: number };
  business_assumptions: { retention_cost: number; churn_loss: number };
  test: {
    roc_auc: number; pr_auc: number; brier: number;
    at_f1_optimal: { recall: number; precision: number; f1: number; accuracy: number };
    roc_curve: { fpr: number; tpr: number }[];
    pr_curve: { recall: number; precision: number }[];
    calibration: { predicted: number; observed: number }[];
    gains: { pct_contacted: number; pct_churners_captured: number }[];
  };
  mcnemar_vs_champion: Record<string, { a_right_b_wrong: number; a_wrong_b_right: number; p_value: number }>;
  permutation_importance: { feature: string; importance: number; std: number }[];
};
const m = metricsJson as unknown as Metrics;

const f3 = (v: number) => v.toFixed(3);
const fmtParam = (v: unknown) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toPrecision(3)) : String(v));

export default function ModelPage() {
  const t = m.test;
  const top20 = m.test.gains.find((g) => g.pct_contacted === 20)!;
  return (
    <>
      <PageHeader eyebrow="Model evaluation" title={`Champion model: ${m.champion}`}>
        Seven algorithms were compared with {5}-fold stratified cross-validation on the training set ({m.dataset.train_rows.toLocaleString()} customers).
        The top three were tuned with randomized search, and the champion was evaluated once on a held-out test set of{" "}
        {m.dataset.test_rows.toLocaleString()} customers. Selection rule: {m.selection_rule}.
      </PageHeader>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Test ROC-AUC" value={f3(t.roc_auc)} sub="ranking quality (0.5 = random)" />
        <Stat label="Test PR-AUC" value={f3(t.pr_auc)} sub={`baseline = churn rate ${pct(m.dataset.churn_rate)}`} />
        <Stat label={`Recall @ t=${m.thresholds.f1_optimal}`} value={pct(t.at_f1_optimal.recall)} sub={`precision ${pct(t.at_f1_optimal.precision)} · F1 ${f3(t.at_f1_optimal.f1)}`} tone="churn" />
        <Stat label="Top 20% riskiest" value={pct(top20.pct_churners_captured, 0)} sub={`of all churners captured (${(top20.pct_churners_captured / 0.2).toFixed(1)}x lift)`} tone="stay" />
      </div>

      <Section title="1 · Cross-validated comparison (training set)" note="Mean ± std over 5 folds. Sorted by ROC-AUC." className="mt-6">
        <div className="overflow-x-auto">
          <table className="data num">
            <thead>
              <tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1 @0.5</th><th>Recall @0.5</th><th>Precision @0.5</th><th>Accuracy</th></tr>
            </thead>
            <tbody>
              {m.cv_comparison.map((r) => (
                <tr key={String(r.model)} className={r.model === m.champion ? "bg-stay-soft/60" : ""}>
                  <td className="font-medium">{String(r.model)}</td>
                  <td>{f3(Number(r.roc_auc_mean))} <span className="text-muted">± {f3(Number(r.roc_auc_std))}</span></td>
                  <td>{f3(Number(r.pr_auc_mean))}</td>
                  <td>{f3(Number(r.f1_mean))}</td>
                  <td>{f3(Number(r.recall_mean))}</td>
                  <td>{f3(Number(r.precision_mean))}</td>
                  <td>{f3(Number(r.accuracy_mean))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-muted">
          Note how accuracy is misleading on imbalanced data: the majority-class baseline already scores {pct(Number(m.cv_comparison.find((r) => String(r.model).startsWith("Baseline"))!.accuracy_mean))}.
        </p>
      </Section>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Section title="2 · Hyper-parameter tuning" note="RandomizedSearchCV, 5-fold, optimising ROC-AUC. Test scores shown for transparency only — they were not used for selection.">
          <table className="data num">
            <thead><tr><th>Model</th><th>CV AUC</th><th>Test AUC</th><th>Test PR-AUC</th></tr></thead>
            <tbody>
              {Object.entries(m.tuned).map(([name, v]) => (
                <tr key={name} className={name === m.champion ? "bg-stay-soft/60" : ""}>
                  <td className="font-medium">{name}{name === m.champion && " ★"}</td>
                  <td>{f3(v.cv_roc_auc)} <span className="text-muted">± {f3(v.cv_roc_auc_std)}</span></td>
                  <td>{f3(v.test.roc_auc)}</td>
                  <td>{f3(v.test.pr_auc)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-4 space-y-1 text-xs text-muted">
            {Object.entries(m.tuned).map(([name, v]) => (
              <p key={name}><b className="text-ink">{name}:</b> {Object.entries(v.params).map(([k, val]) => `${k}=${fmtParam(val)}`).join(", ")}</p>
            ))}
          </div>
        </Section>

        <Section title="3 · Are the differences real?" note="McNemar's test on the test set (threshold 0.5). Compares where the champion and each challenger disagree.">
          <table className="data num">
            <thead><tr><th>Champion vs.</th><th>Only champion right</th><th>Only challenger right</th><th>p-value</th></tr></thead>
            <tbody>
              {Object.entries(m.mcnemar_vs_champion).map(([name, r]) => (
                <tr key={name}>
                  <td className="font-medium">{name}</td>
                  <td>{r.a_right_b_wrong}</td>
                  <td>{r.a_wrong_b_right}</td>
                  <td>{r.p_value.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted">
            {Object.values(m.mcnemar_vs_champion).every((r) => r.p_value >= 0.05)
              ? "None of the differences are statistically significant (p ≥ 0.05), so the simpler, fully interpretable model is the better engineering choice."
              : "At least one challenger differs significantly (p < 0.05); see the table."}{" "}
            The feature-engineering ablation below tests whether the engineered features add signal beyond the raw ones.
          </p>
          <table className="data num mt-4">
            <thead><tr><th>Model</th><th>Engineered features</th><th>CV ROC-AUC</th><th>CV PR-AUC</th></tr></thead>
            <tbody>
              {m.ablation.map((a) => (
                <tr key={a.model + a.engineered_features}>
                  <td>{a.model}</td><td>{a.engineered_features ? "Yes" : "No"}</td>
                  <td>{f3(a.roc_auc_mean)} <span className="text-muted">± {f3(a.roc_auc_std)}</span></td><td>{f3(a.pr_auc_mean)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Section title="ROC curve (test)"><CurveChart data={t.roc_curve} x="fpr" y="tpr" xLabel="False positive rate" yLabel="True positive rate" diagonal /></Section>
        <Section title="Precision–recall (test)"><CurveChart data={t.pr_curve} x="recall" y="precision" xLabel="Recall" yLabel="Precision" color={STAY} /></Section>
        <Section title="Calibration (test)" note={`Brier score ${f3(t.brier)} — points near the diagonal mean predicted probabilities match observed churn rates.`}><CalibrationChart data={t.calibration} /></Section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Section title="Cumulative gains" note="Contacting customers in order of predicted risk captures churners far faster than random outreach.">
          <GainsChart data={t.gains} />
        </Section>
        <Section title="Permutation importance (test)" note="Drop in ROC-AUC when a feature's values are shuffled (15 repeats).">
          <HBar data={m.permutation_importance.slice(0, 12).map((d) => ({ ...d, feature: pretty(d.feature) }))} valueKey="importance" labelKey="feature" />
        </Section>
      </div>

      <div className="mt-4">
        <ThresholdExplorer f1Opt={m.thresholds.f1_optimal} costOpt={m.thresholds.cost_optimal} costs={m.business_assumptions} />
      </div>
    </>
  );
}
