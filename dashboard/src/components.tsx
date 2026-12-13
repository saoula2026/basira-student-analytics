import type { ReactNode } from "react";
import type { Row } from "./api";

export function num(row: Row, key: string): number {
  const value = row[key];
  return typeof value === "number" ? value : Number.NaN;
}

export function fmt(value: unknown, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

export function fmtInt(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.round(value).toLocaleString()
    : "—";
}

export function StatCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <div className="card stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub ? <div className="stat-sub">{sub}</div> : null}
    </div>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div className="error-box" role="alert">
      <strong>Something went wrong.</strong> {message}
      <div className="hint">
        Start the API with <code>make api</code> (install{" "}
        <code>.[dev,ml,api]</code> first), then refresh.
      </div>
    </div>
  );
}

export function BarRow({
  label,
  value,
  max,
  suffix = "",
}: {
  label: string;
  value: number;
  max: number;
  suffix?: string;
}) {
  const width =
    Number.isFinite(value) && max > 0
      ? Math.min(100, Math.max(0, (value / max) * 100))
      : 0;
  return (
    <div className="bar-row">
      <div className="bar-label" title={label}>
        {label}
      </div>
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${width}%` }} />
      </div>
      <div className="bar-value">
        {Number.isFinite(value) ? `${value.toFixed(3)}${suffix}` : "—"}
      </div>
    </div>
  );
}

export function SignedBar({
  label,
  value,
  maxAbs,
}: {
  label: string;
  value: number;
  maxAbs: number;
}) {
  const pct =
    Number.isFinite(value) && maxAbs > 0
      ? Math.min(50, (Math.abs(value) / maxAbs) * 50)
      : 0;
  const positive = value >= 0;
  return (
    <div className="bar-row">
      <div className="bar-label" title={label}>
        {label}
      </div>
      <div className="signed-track">
        <div className="signed-axis" />
        <div
          className={`signed-fill ${positive ? "pos" : "neg"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="bar-value">
        {Number.isFinite(value) ? `${value >= 0 ? "+" : ""}${value.toFixed(3)}` : "—"}
      </div>
    </div>
  );
}

export interface Column {
  key: string;
  label: string;
  format?: "fixed" | "int" | "raw";
  digits?: number;
}

function cellText(value: unknown, column: Column): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (column.format === "int") return fmtInt(value);
  if (typeof value === "number") return fmt(value, column.digits ?? 3);
  return String(value);
}

export function DataTable({
  columns,
  rows,
  caption,
}: {
  columns: Column[];
  rows: Row[];
  caption?: string;
}) {
  if (rows.length === 0) {
    return <p className="empty-note">No data available from the API yet.</p>;
  }
  return (
    <div className="table-wrap">
      <table>
        {caption ? <caption>{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.key}>{column.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column) => (
                <td key={column.key}>{cellText(row[column.key], column)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Caveat({ children }: { children: ReactNode }) {
  return <div className="caveat">{children}</div>;
}
