import { useEffect, useState, type ReactNode } from "react";
import type { Row } from "./api";
import { clamp, fmt, fmtInt, modelLabel, num } from "./format";

export type IconName =
  | "grid"
  | "gauge"
  | "target"
  | "pulse"
  | "alert"
  | "check"
  | "info"
  | "table"
  | "arrow"
  | "layers"
  | "users"
  | "clock";

const ICON_PATHS: Record<IconName, ReactNode> = {
  grid: (
    <>
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </>
  ),
  gauge: (
    <>
      <path d="M4 17a8 8 0 1 1 16 0" />
      <path d="m12 13 4.5-4.5" />
      <circle cx="12" cy="17" r="1.2" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="4" />
      <circle cx="12" cy="12" r="1" />
    </>
  ),
  pulse: <path d="M3 12h4l2.5-7 4 14 2.5-7h5" />,
  alert: (
    <>
      <path d="M12 3 2.8 19a1.4 1.4 0 0 0 1.2 2h16a1.4 1.4 0 0 0 1.2-2L12 3Z" />
      <path d="M12 9v4" />
      <path d="M12 17h.01" />
    </>
  ),
  check: (
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="m8.5 12 2.4 2.4 4.6-4.8" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M12 11v5" />
      <path d="M12 8h.01" />
    </>
  ),
  table: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M3 9h18" />
      <path d="M3 14h18" />
      <path d="M9 9v11" />
    </>
  ),
  arrow: <path d="M5 12h14M13 6l6 6-6 6" />,
  layers: (
    <>
      <path d="m12 3 9 5-9 5-9-5 9-5Z" />
      <path d="m3 13 9 5 9-5" />
    </>
  ),
  users: (
    <>
      <circle cx="9" cy="8" r="3" />
      <path d="M3 20a6 6 0 0 1 12 0" />
      <path d="M16 5a3 3 0 0 1 0 6" />
      <path d="M18 20a6 6 0 0 0-2-4.5" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M12 7v5l3 2" />
    </>
  ),
};

export function Icon({ name, size = 20 }: { name: IconName; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {ICON_PATHS[name]}
    </svg>
  );
}

export type Tone = "ok" | "warn" | "bad" | "neutral" | "brand";

export function StatusPill({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className={`status-pill ${tone}`}>
      <span className="status-dot" aria-hidden="true" />
      {children}
    </span>
  );
}

export function StatCard({
  icon,
  label,
  value,
  sub,
  tone = "brand",
  loading = false,
}: {
  icon: IconName;
  label: string;
  value: string;
  sub?: string;
  tone?: Tone;
  loading?: boolean;
}) {
  return (
    <article className={`stat-card tone-${tone}`}>
      <div className="stat-icon" aria-hidden="true">
        <Icon name={icon} size={18} />
      </div>
      <div className="stat-body">
        <div className="stat-label">{label}</div>
        {loading ? (
          <div className="skeleton skeleton-stat" aria-hidden="true" />
        ) : (
          <div className="stat-value">{value}</div>
        )}
        {sub ? <div className="stat-sub">{sub}</div> : null}
      </div>
    </article>
  );
}

export function Panel({
  id,
  title,
  description,
  eyebrow,
  actions,
  children,
  className = "",
}: {
  id?: string;
  title: string;
  description?: string;
  eyebrow?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`.trim()} id={id}>
      <header className="panel-head">
        <div>
          {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
          <h2>{title}</h2>
          {description ? <p className="panel-sub">{description}</p> : null}
        </div>
        {actions ? <div className="panel-actions">{actions}</div> : null}
      </header>
      {children}
    </section>
  );
}

export function Skeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div className="skeleton-group" aria-hidden="true">
      {Array.from({ length: lines }, (_, index) => (
        <div
          key={index}
          className="skeleton skeleton-line"
          style={{ width: `${92 - index * 9}%` }}
        />
      ))}
    </div>
  );
}

export function ErrorBox({
  title = "Something went wrong",
  message,
  hint,
  onRetry,
}: {
  title?: string;
  message: string;
  hint?: ReactNode;
  onRetry?: () => void;
}) {
  return (
    <div className="error-box" role="alert">
      <div className="error-icon">
        <Icon name="alert" size={20} />
      </div>
      <div>
        <strong>{title}.</strong> {message}
        <div className="hint">
          {hint ?? (
            <>
              Start the API with <code>make api</code> (install <code>.[dev,ml,api]</code>{" "}
              first), then retry. Read-only pages also need the committed report tables.
            </>
          )}
        </div>
        {onRetry ? (
          <button type="button" className="button secondary small" onClick={onRetry}>
            Retry
          </button>
        ) : null}
      </div>
    </div>
  );
}

export function EmptyNote({ children }: { children: ReactNode }) {
  return <p className="empty-note">{children}</p>;
}

export function Caveat({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div className="caveat">
      <Icon name="info" size={18} />
      <div>
        {title ? <strong>{title} </strong> : null}
        {children}
      </div>
    </div>
  );
}

export interface Column {
  key: string;
  label: string;
  numeric?: boolean;
  format?: "fixed" | "int" | "raw";
  digits?: number;
  render?: (row: Row) => ReactNode;
}

function cellText(value: unknown, column: Column): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (column.format === "int") return fmtInt(value);
  if (typeof value === "number") return fmt(value, column.digits ?? 3);
  return String(value);
}

export function DataTable({
  columns,
  rows,
  caption,
  rowClassName,
}: {
  columns: Column[];
  rows: Row[];
  caption?: string;
  rowClassName?: (row: Row, index: number) => string | undefined;
}) {
  if (rows.length === 0) {
    return <EmptyNote>No data available from the API yet.</EmptyNote>;
  }
  return (
    <div
      className="table-scroll"
      tabIndex={0}
      role="region"
      aria-label={caption ?? "Data table"}
    >
      <table className="data-table">
        {caption ? <caption>{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                className={column.numeric ? "num" : undefined}
              >
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index} className={rowClassName?.(row, index)}>
              {columns.map((column) => (
                <td
                  key={column.key}
                  data-label={column.label}
                  className={column.numeric ? "num" : undefined}
                >
                  {column.render ? column.render(row) : cellText(row[column.key], column)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function MeterCell({
  value,
  tone = "brand",
  max = 1,
}: {
  value: number;
  tone?: "brand" | "danger" | "good";
  max?: number;
}) {
  const pct = Number.isFinite(value) && max > 0 ? clamp((value / max) * 100, 0, 100) : 0;
  return (
    <span className="meter-cell">
      <span className="meter-track" aria-hidden="true">
        <span className={`meter-fill ${tone}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="meter-value">{Number.isFinite(value) ? value.toFixed(3) : "—"}</span>
    </span>
  );
}

export function BarRow({
  label,
  value,
  max,
  tone = "brand",
  formatValue,
}: {
  label: string;
  value: number;
  max: number;
  tone?: "brand" | "accent" | "good" | "danger";
  formatValue?: (value: number) => string;
}) {
  const width =
    Number.isFinite(value) && max > 0 ? clamp((value / max) * 100, 0, 100) : 0;
  return (
    <div className="bar-row">
      <div className="bar-label" title={label}>
        {label}
      </div>
      <div className="bar-track" aria-hidden="true">
        <div className={`bar-fill ${tone}`} style={{ width: `${width}%` }} />
      </div>
      <div className="bar-value">
        {Number.isFinite(value)
          ? formatValue
            ? formatValue(value)
            : value.toFixed(3)
          : "—"}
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
      ? clamp((Math.abs(value) / maxAbs) * 50, 0, 50)
      : 0;
  const positive = Number.isFinite(value) && value >= 0;
  return (
    <div className="bar-row signed-row">
      <div className="bar-label" title={label}>
        {label}
      </div>
      <div className="signed-track" aria-hidden="true">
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

const CHART_COLORS: Record<string, string> = {
  logistic_regression: "var(--chart-1)",
  random_forest: "var(--chart-2)",
  xgboost: "var(--chart-3)",
};

function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof window === "undefined" ? false : window.matchMedia(query).matches,
  );

  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setMatches(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);

  return matches;
}

export function CostChart({ costs }: { costs: Row[] }) {
  const compact = useMediaQuery("(max-width: 700px)");
  const ratios = [1, 3, 5, 10];
  const models = [...new Set(costs.map((row) => String(row["model"])))];
  if (models.length === 0) {
    return <EmptyNote>No cost rows available from the API yet.</EmptyNote>;
  }

  const series = models.map((model) => ({
    model,
    points: ratios.map((ratio) => {
      const row = costs.find(
        (candidate) =>
          String(candidate["model"]) === model && num(candidate, "ratio") === ratio,
      );
      return { ratio, value: num(row, "cost_per_1000") };
    }),
  }));

  const values = series.flatMap((entry) =>
    entry.points.map((point) => point.value).filter(Number.isFinite),
  );
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;
  const pad = Math.max((max - min) * 0.12, max * 0.01, 1);

  // Compact viewBox on phones so all four ratios fit without horizontal
  // scrolling; desktop keeps room for end-of-line model labels.
  const width = compact ? 360 : 720;
  const height = compact ? 250 : 310;
  const margin = compact
    ? { top: 14, right: 16, bottom: 46, left: 48 }
    : { top: 20, right: 150, bottom: 52, left: 72 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = (index: number) =>
    margin.left + (index / (ratios.length - 1)) * plotWidth;
  const y = (value: number) =>
    margin.top + plotHeight - ((value - (min - pad)) / (max + pad - (min - pad))) * plotHeight;

  const tickCount = compact ? 4 : 5;
  const ticks = Array.from({ length: tickCount }, (_, index) => {
    const value = min - pad + ((max + pad - (min - pad)) * index) / (tickCount - 1);
    return { value, y: y(value) };
  });

  return (
    <figure className="chart-figure">
      <div className="chart-legend">
        {series.map((entry) => (
          <span key={entry.model}>
            <span
              className="legend-swatch"
              style={{ background: CHART_COLORS[entry.model] ?? "var(--ink-muted)" }}
            />
            {modelLabel(entry.model)}
          </span>
        ))}
      </div>
      <div className="chart-scroll">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="cost-chart"
          role="img"
          aria-label="Cost per 1,000 students by false-negative to false-positive cost ratio"
        >
          {ticks.map((tick) => (
            <g key={tick.value}>
              <line
                x1={margin.left}
                x2={width - margin.right}
                y1={tick.y}
                y2={tick.y}
                className="chart-grid"
              />
              <text x={margin.left - 8} y={tick.y + 4} textAnchor="end" className="chart-axis">
                {Math.round(tick.value)}
              </text>
            </g>
          ))}
          {ratios.map((ratio, index) => (
            <text
              key={ratio}
              x={x(index)}
              y={height - margin.bottom + 20}
              textAnchor="middle"
              className="chart-axis"
            >
              {ratio}:1
            </text>
          ))}
          <text
            x={margin.left + plotWidth / 2}
            y={height - 6}
            textAnchor="middle"
            className="chart-axis-title"
          >
            FN:FP cost ratio
          </text>
          <text
            transform={`translate(${compact ? 12 : 18} ${margin.top + plotHeight / 2}) rotate(-90)`}
            textAnchor="middle"
            className="chart-axis-title"
          >
            Cost per 1,000 students (FP = 1)
          </text>
          {series.map((entry) => {
            const points = entry.points
              .map((point, index) => ({ ...point, x: x(index), y: y(point.value) }))
              .filter((point) => Number.isFinite(point.value));
            const path = points
              .map((point, index) => `${index === 0 ? "M" : "L"}${point.x} ${point.y}`)
              .join(" ");
            const color = CHART_COLORS[entry.model] ?? "var(--ink-muted)";
            const last = points[points.length - 1];
            return (
              <g key={entry.model}>
                <path d={path} fill="none" stroke={color} strokeWidth={compact ? 2.2 : 2.6} />
                {points.map((point) => (
                  <circle
                    key={point.ratio}
                    cx={point.x}
                    cy={point.y}
                    r={compact ? 3 : 4}
                    fill={color}
                  >
                    <title>
                      {`${modelLabel(entry.model)} at ${point.ratio}:1 — ${point.value.toFixed(3)}`}
                    </title>
                  </circle>
                ))}
                {!compact && last ? (
                  <text x={last.x + 10} y={last.y + 4} className="chart-end-label" fill={color}>
                    {modelLabel(entry.model)}
                  </text>
                ) : null}
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption>
        Y-axis is zoomed to the observed range so small differences stay visible; exact values
        are in the table. Costs are relative units, not money.
      </figcaption>
    </figure>
  );
}
