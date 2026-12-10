"use client";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Scatter, ComposedChart, Tooltip, XAxis, YAxis,
} from "recharts";

export const CHURN = "#d8453f";
export const STAY = "#3b6ea5";
const GRID = "#ecece8";
const AXIS = { fontSize: 12, fill: "#60646c" };
const TICKS = [0, 0.25, 0.5, 0.75, 1];
const pctFmt = (v: number) => `${Math.round(v * 100)}%`;

type CatRow = { value: string; churn_rate: number; customers: number };

export function ChurnRateBars({ data, overall, height = 220 }: { data: CatRow[]; overall: number; height?: number }) {
  const rows = [...data].sort((a, b) => b.churn_rate - a.churn_rate);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} layout="vertical" margin={{ left: 10, right: 30 }}>
        <CartesianGrid horizontal={false} stroke={GRID} />
        <XAxis type="number" domain={[0, 0.6]} tickFormatter={pctFmt} tick={AXIS} />
        <YAxis type="category" dataKey="value" width={150} tick={AXIS} />
        <Tooltip
          formatter={(v) => [pctFmt(Number(v)), "Churn rate"]}
          labelFormatter={(l, p) => `${l} · ${p?.[0]?.payload?.customers?.toLocaleString() ?? ""} customers`}
        />
        <ReferenceLine x={overall} stroke="#60646c" strokeDasharray="4 4" label={{ value: "avg", position: "top", fontSize: 11, fill: "#60646c" }} />
        <Bar dataKey="churn_rate" fill={CHURN} radius={[0, 4, 4, 0]} barSize={18} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function StackedHistogram({ data, xLabel }: { data: { bin: string; retained: number; churned: number }[]; xLabel: string }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ bottom: 20 }}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis dataKey="bin" tick={AXIS} label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12, fill: "#60646c" }} />
        <YAxis tick={AXIS} />
        <Tooltip />
        <Legend verticalAlign="top" height={28} iconType="circle" />
        <Bar dataKey="retained" name="Retained" stackId="a" fill={STAY} />
        <Bar dataKey="churned" name="Churned" stackId="a" fill={CHURN} radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function CurveChart({ data, x, y, xLabel, yLabel, diagonal = false, color = CHURN }: {
  data: Record<string, number>[]; x: string; y: string; xLabel: string; yLabel: string; diagonal?: boolean; color?: string;
}) {
  const withDiag = data.map((d) => ({ ...d, diag: d[x] }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={withDiag} margin={{ bottom: 20, left: 5 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey={x} type="number" domain={[0, 1]} ticks={TICKS} tick={AXIS} tickFormatter={(v) => v.toFixed(2)}
          label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12, fill: "#60646c" }} />
        <YAxis type="number" domain={[0, 1]} ticks={TICKS} tick={AXIS} tickFormatter={(v) => v.toFixed(2)}
          label={{ value: yLabel, angle: -90, position: "insideLeft", fontSize: 12, fill: "#60646c" }} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} labelFormatter={(l) => `${xLabel}: ${Number(l).toFixed(3)}`} />
        {diagonal && <Line dataKey="diag" stroke="#b0b0aa" strokeDasharray="4 4" dot={false} isAnimationActive={false} />}
        <Line dataKey={y} stroke={color} strokeWidth={2.5} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function CalibrationChart({ data }: { data: { predicted: number; observed: number }[] }) {
  const line = [{ predicted: 0, ideal: 0 }, { predicted: 1, ideal: 1 }];
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart margin={{ bottom: 20 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="predicted" type="number" domain={[0, 1]} ticks={TICKS} tick={AXIS} tickFormatter={(v) => v.toFixed(2)}
          label={{ value: "Predicted probability", position: "insideBottom", offset: -10, fontSize: 12, fill: "#60646c" }} />
        <YAxis type="number" domain={[0, 1]} ticks={TICKS} tick={AXIS} tickFormatter={(v) => v.toFixed(2)} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} />
        <Line data={line} dataKey="ideal" stroke="#b0b0aa" strokeDasharray="4 4" dot={false} isAnimationActive={false} name="Perfect" />
        <Line data={data} dataKey="observed" stroke="#2f8f5b" strokeWidth={2} isAnimationActive={false} name="Observed" />
        <Scatter data={data} dataKey="observed" fill="#2f8f5b" />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function GainsChart({ data }: { data: { pct_contacted: number; pct_churners_captured: number }[] }) {
  const rows = [{ pct_contacted: 0, pct_churners_captured: 0, random: 0 }, ...data.map((d) => ({ ...d, random: d.pct_contacted / 100 }))];
  return (
    <ResponsiveContainer width="100%" height={260}>
      <AreaChart data={rows} margin={{ bottom: 20 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="pct_contacted" tick={AXIS} tickFormatter={(v) => `${v}%`}
          label={{ value: "Customers contacted (highest risk first)", position: "insideBottom", offset: -10, fontSize: 12, fill: "#60646c" }} />
        <YAxis tick={AXIS} tickFormatter={pctFmt} domain={[0, 1]} />
        <Tooltip formatter={(v) => pctFmt(Number(v))} labelFormatter={(l) => `Top ${l}% contacted`} />
        <Area dataKey="pct_churners_captured" name="Model" stroke={CHURN} fill={CHURN} fillOpacity={0.12} strokeWidth={2} isAnimationActive={false} />
        <Line dataKey="random" name="Random" stroke="#b0b0aa" strokeDasharray="4 4" dot={false} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function HBar({ data, valueKey, labelKey, color = STAY, format = (v: number) => v.toFixed(3), height }: {
  data: Record<string, string | number>[]; valueKey: string; labelKey: string; color?: string; format?: (v: number) => string; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height ?? Math.max(180, data.length * 30)}>
      <BarChart data={data} layout="vertical" margin={{ left: 10, right: 30 }}>
        <CartesianGrid horizontal={false} stroke={GRID} />
        <XAxis type="number" tick={AXIS} tickFormatter={(v) => format(Number(v))} />
        <YAxis type="category" dataKey={labelKey} width={160} tick={AXIS} />
        <Tooltip formatter={(v) => format(Number(v))} />
        <Bar dataKey={valueKey} fill={color} radius={[0, 4, 4, 0]} barSize={16} />
      </BarChart>
    </ResponsiveContainer>
  );
}
