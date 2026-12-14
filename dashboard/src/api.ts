import type { Dict } from "./i18n";

const BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
  "http://127.0.0.1:8000";

export type Row = Record<string, unknown>;

export interface Summary {
  selected_model: string;
  cv_macro_f1_mean: number | null;
  test_macro_f1: number | null;
  fit_seconds: number | null;
  model_size: number | null;
  prediction_ready: boolean;
  positioning?: string;
}

export interface PredictResponse {
  dropout_probability: number;
  predicted_label: number;
  threshold: number;
  model: string;
  /** Optional features filled server-side with locked-train baselines. */
  imputed_features?: string[];
  imputed_count?: number;
  /** Probability within the near-threshold band of the demo cutoff (Stage H). */
  near_threshold?: boolean;
  /** Categorical codes unseen in locked training data (encoder ignored them). */
  unsupported_features?: string[];
}

export type ApiErrorCode = "unreachable" | "unavailable" | "rejected" | "http";

/**
 * Coded API failure. The transport layer maps every failure to a code
 * (never echoing backend `detail`, which can embed internal paths);
 * UI layers render the code through the active language dictionary.
 */
export class ApiClientError extends Error {
  readonly code: ApiErrorCode;
  readonly status?: number;

  constructor(code: ApiErrorCode, status?: number) {
    super(code === "http" && status !== undefined ? `http ${status}` : code);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
  }
}

export function localizedApiError(reason: unknown, apiErrors: Dict["apiErrors"]): string {
  if (reason instanceof ApiClientError) {
    switch (reason.code) {
      case "unreachable":
        return apiErrors.unreachable;
      case "unavailable":
        return apiErrors.unavailable;
      case "rejected":
        return apiErrors.rejected;
      case "http":
        return apiErrors.http(reason.status ?? 0);
    }
  }
  return reason instanceof Error ? reason.message : String(reason);
}

async function getJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`);
  } catch {
    throw new ApiClientError("unreachable");
  }
  if (!response.ok) {
    throw new ApiClientError("http", response.status);
  }
  return (await response.json()) as T;
}

export function getSummary(): Promise<Summary> {
  return getJson<Summary>("/api/v1/summary");
}

export function getPerformanceModels(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/performance/models");
}

export function getCosts(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/performance/costs");
}

export function getFrontier(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/performance/frontier");
}

export function getOutliers(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/rq/outliers");
}

export function getTransfer(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/rq/transfer");
}

export function getShapImportance(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/shap/importance");
}

export function getShapStability(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/shap/stability");
}

export function getCases(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/shap/cases");
}

export function getFairness(): Promise<Row[]> {
  return getJson<Row[]>("/api/v1/fairness");
}

export async function predict(
  features: Record<string, number>,
): Promise<PredictResponse> {
  let response: Response;
  try {
    response = await fetch(`${BASE}/api/v1/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    });
  } catch {
    throw new ApiClientError("unreachable");
  }
  if (!response.ok) {
    if (response.status === 503) {
      throw new ApiClientError("unavailable", 503);
    }
    if (response.status === 422) {
      throw new ApiClientError("rejected", 422);
    }
    throw new ApiClientError("http", response.status);
  }
  return (await response.json()) as PredictResponse;
}
