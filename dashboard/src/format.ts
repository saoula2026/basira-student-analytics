import type { Row } from "./api";

export const MODEL_LABELS: Record<string, string> = {
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
};

export function num(row: Row | undefined, key: string): number {
  const value = row?.[key];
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

export function modelLabel(name: string): string {
  return MODEL_LABELS[name] ?? prettyToken(name);
}

export function prettyToken(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function detectorLabel(value: string): string {
  const labels: Record<string, string> = {
    none: "No removal",
    isolation_forest: "Isolation Forest",
    pca_dbscan: "PCA + DBSCAN",
  };
  return labels[value] ?? prettyToken(value);
}

export function scenarioLabel(value: string): string {
  const sensitivity = value.endsWith("_sensitivity");
  const base = sensitivity ? value.slice(0, -"_sensitivity".length) : value;
  const [source, target] = base.split("_to_");
  if (!source || !target) return prettyToken(value);
  const name = (token: string) => token.toUpperCase();
  return `${name(source)} → ${name(target)}${sensitivity ? " (sensitivity)" : ""}`;
}

export function caseCategoryLabel(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function caseOptionLabel(category: string, position: unknown): string {
  return `${caseCategoryLabel(category)} · test row ${fmtInt(position)}`;
}

export function percent(value: number, digits = 1): string {
  return Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—";
}

export function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}
