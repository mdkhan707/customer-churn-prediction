"use client";
import { useMemo, useState } from "react";
import preds from "@/data/test-predictions.json";
import { pct } from "./ui";

const { proba, label } = preds as { proba: number[]; label: number[] };

export default function ThresholdExplorer({ f1Opt, costOpt, costs }: {
  f1Opt: number; costOpt: number; costs: { retention_cost: number; churn_loss: number };
}) {
  const [t, setT] = useState(f1Opt);
  const [offer, setOffer] = useState(costs.retention_cost);
  const [loss, setLoss] = useState(costs.churn_loss);

  const s = useMemo(() => {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    proba.forEach((p, i) => {
      const flag = p >= t;
      if (flag && label[i]) tp++; else if (flag) fp++; else if (label[i]) fn++; else tn++;
    });
    const precision = tp / Math.max(tp + fp, 1);
    const recall = tp / Math.max(tp + fn, 1);
    const f1 = (2 * precision * recall) / Math.max(precision + recall, 1e-9);
    const cost = (tp + fp) * offer + fn * loss;
    const noModel = (tp + fn) * loss;
    return { tp, fp, fn, tn, precision, recall, f1, cost, saving: noModel - cost };
  }, [t, offer, loss]);

  const cell = "rounded-lg p-3 text-center";
  return (
    <section className="card">
      <h2 className="font-semibold">Threshold explorer (held-out test set, {proba.length.toLocaleString()} customers)</h2>
      <p className="mt-1 text-sm text-muted">
        A probability is only useful once you decide where to act. Slide the threshold and adjust the business assumptions:
        every flagged customer receives an offer; every missed churner costs the lost revenue. Thresholds were chosen on
        out-of-fold training predictions: F1-optimal = {f1Opt}, cost-optimal = {costOpt}.
      </p>
      <div className="mt-5 grid gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          <label className="block text-sm">
            <span className="flex justify-between"><span className="text-muted">Decision threshold</span><b className="num">{t.toFixed(2)}</b></span>
            <input type="range" min={0.05} max={0.95} step={0.01} value={t} onChange={(e) => setT(Number(e.target.value))} className="mt-2 w-full accent-[#d8453f]" />
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className="text-sm"><span className="text-muted">Cost of a retention offer ($)</span>
              <input type="number" min={0} value={offer} onChange={(e) => setOffer(Number(e.target.value))} className="mt-1" /></label>
            <label className="text-sm"><span className="text-muted">Revenue lost per churner ($)</span>
              <input type="number" min={0} value={loss} onChange={(e) => setLoss(Number(e.target.value))} className="mt-1" /></label>
          </div>
          <div className="grid grid-cols-3 gap-3 text-sm">
            <div><p className="label">Precision</p><p className="num text-xl font-semibold">{pct(s.precision)}</p></div>
            <div><p className="label">Recall</p><p className="num text-xl font-semibold">{pct(s.recall)}</p></div>
            <div><p className="label">F1</p><p className="num text-xl font-semibold">{s.f1.toFixed(3)}</p></div>
          </div>
          <p className="text-sm">
            Total cost <b className="num">${s.cost.toLocaleString()}</b> · saving vs. doing nothing{" "}
            <b className={`num ${s.saving >= 0 ? "text-ok" : "text-churn"}`}>${s.saving.toLocaleString()}</b>
          </p>
        </div>
        <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-sm num">
          <div />
          <div className="label text-center">Predicted: stay</div>
          <div className="label text-center">Predicted: churn</div>
          <div className="label self-center">Actual: stay</div>
          <div className={`${cell} bg-stay-soft`}><p className="text-2xl font-semibold">{s.tn}</p><p className="text-xs text-muted">true negatives</p></div>
          <div className={`${cell} bg-amber-50`}><p className="text-2xl font-semibold">{s.fp}</p><p className="text-xs text-muted">wasted offers</p></div>
          <div className="label self-center">Actual: churn</div>
          <div className={`${cell} bg-churn-soft`}><p className="text-2xl font-semibold">{s.fn}</p><p className="text-xs text-muted">missed churners</p></div>
          <div className={`${cell} bg-emerald-50`}><p className="text-2xl font-semibold">{s.tp}</p><p className="text-xs text-muted">caught churners</p></div>
        </div>
      </div>
    </section>
  );
}
