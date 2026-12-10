"use client";
import { useState } from "react";
import Papa from "papaparse";
import { Download, Upload } from "lucide-react";
import { MODEL, parseCustomer, predict, riskTier } from "@/lib/model";
import { PageHeader, pct, Stat } from "@/components/ui";

type Scored = { id: string; p: number; tier: string; flagged: boolean; row: Record<string, string> };
type Failed = { line: number; error: string };

export default function BatchPage() {
  const [rows, setRows] = useState<Scored[]>([]);
  const [errors, setErrors] = useState<Failed[]>([]);
  const [fileName, setFileName] = useState("");
  const threshold = MODEL.thresholds!.f1_optimal;

  function score(text: string, name: string) {
    const parsed = Papa.parse<Record<string, string>>(text, { header: true, skipEmptyLines: true });
    const ok: Scored[] = [];
    const bad: Failed[] = [];
    parsed.data.forEach((r, i) => {
      const c = parseCustomer(r);
      if (!c.ok) return bad.push({ line: i + 2, error: c.error });
      const p = predict(c.value);
      ok.push({ id: r.customerID ?? `row-${i + 1}`, p, tier: riskTier(p).label, flagged: p >= threshold, row: r });
    });
    setRows(ok.sort((a, b) => b.p - a.p));
    setErrors(bad);
    setFileName(name);
  }

  async function onFile(f: File | undefined) {
    if (f) score(await f.text(), f.name);
  }

  async function loadSample() {
    const res = await fetch("/sample-customers.csv");
    score(await res.text(), "sample-customers.csv");
  }

  function download() {
    const csv = Papa.unparse(rows.map((r) => ({ ...r.row, churn_probability: r.p.toFixed(4), risk_tier: r.tier, flag_for_retention: r.flagged ? "Yes" : "No" })));
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `scored-${fileName || "customers.csv"}` });
    a.click();
    URL.revokeObjectURL(url);
  }

  const flagged = rows.filter((r) => r.flagged);
  const monthlyAtRisk = flagged.reduce((s, r) => s + Number(r.row.MonthlyCharges || 0), 0);

  return (
    <>
      <PageHeader eyebrow="Batch scoring" title="Score a whole customer list">
        Upload a CSV in the Telco format (same columns as the original dataset; <code>Churn</code> is ignored if present). The
        file is processed entirely in your browser and never uploaded to a server. Customers are flagged at the F1-optimal threshold ({threshold}).
      </PageHeader>

      <div className="card flex flex-wrap items-center gap-3">
        <label className="btn cursor-pointer">
          <Upload size={16} /> Upload CSV
          <input type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
        </label>
        <button className="btn-ghost" onClick={loadSample}>Try the 60-customer sample</button>
        <a className="text-sm text-muted underline" href="/sample-customers.csv" download>Download sample / template</a>
        {rows.length > 0 && (
          <button className="btn-ghost ml-auto" onClick={download}><Download size={16} /> Download scored CSV</button>
        )}
      </div>

      {rows.length > 0 && (
        <>
          <div className="mt-4 grid gap-4 sm:grid-cols-3">
            <Stat label="Customers scored" value={rows.length.toLocaleString()} sub={fileName} />
            <Stat label="Flagged for retention" value={`${flagged.length}`} sub={pct(flagged.length / rows.length) + " of list"} tone="churn" />
            <Stat label="Monthly revenue at risk" value={`$${monthlyAtRisk.toFixed(0)}`} sub="sum of flagged customers' bills" />
          </div>

          <div className="card mt-4 overflow-x-auto">
            <table className="data num">
              <thead>
                <tr><th>Customer</th><th>Probability</th><th>Tier</th><th>Contract</th><th>Tenure</th><th>Monthly</th><th>Action</th></tr>
              </thead>
              <tbody>
                {rows.slice(0, 200).map((r) => (
                  <tr key={r.id}>
                    <td className="font-mono text-xs">{r.id}</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <div className="h-2 w-20 rounded bg-line"><div className="h-2 rounded bg-churn" style={{ width: `${r.p * 100}%` }} /></div>
                        {pct(r.p)}
                      </div>
                    </td>
                    <td>{r.tier}</td>
                    <td>{r.row.Contract}</td>
                    <td>{r.row.tenure}</td>
                    <td>${r.row.MonthlyCharges}</td>
                    <td>{r.flagged ? <span className="rounded bg-churn-soft px-2 py-0.5 text-xs text-churn">Contact</span> : <span className="text-xs text-muted">—</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {rows.length > 200 && <p className="mt-3 text-sm text-muted">Showing the 200 highest-risk customers; the download contains all {rows.length}.</p>}
          </div>
        </>
      )}

      {errors.length > 0 && (
        <div className="card mt-4 border-churn/30">
          <h2 className="font-semibold text-churn">{errors.length} row(s) skipped</h2>
          <ul className="mt-2 space-y-1 text-sm text-muted">
            {errors.slice(0, 10).map((e) => <li key={e.line}>Line {e.line}: {e.error}</li>)}
          </ul>
        </div>
      )}
    </>
  );
}
