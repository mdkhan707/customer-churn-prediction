export const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;
export const money = (v: number) => `$${v.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-8">
      <p className="label mb-2">{eyebrow}</p>
      <h1 className="text-3xl font-semibold tracking-tight">{title}</h1>
      {children && <div className="mt-3 max-w-3xl text-muted">{children}</div>}
    </div>
  );
}

export function Stat({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "churn" | "stay" }) {
  const color = tone === "churn" ? "text-churn" : tone === "stay" ? "text-stay" : "text-ink";
  return (
    <div className="card">
      <p className="label">{label}</p>
      <p className={`num mt-2 text-3xl font-semibold tracking-tight ${color}`}>{value}</p>
      {sub && <p className="mt-1 text-sm text-muted">{sub}</p>}
    </div>
  );
}

export function Section({ title, note, children, className = "" }: { title: string; note?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`}>
      <h2 className="font-semibold">{title}</h2>
      {note && <p className="mt-1 text-sm text-muted">{note}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}
