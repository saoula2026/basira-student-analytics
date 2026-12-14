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
}

const UNREACHABLE_MESSAGE =
  "Cannot reach the API server. Check that it is running, then retry.";

/**
 * User-facing API errors are deliberately mapped to plain messages here.
 * Backend `detail` strings can embed internal paths and setup details, so
 * they are never shown to users verbatim.
 */
async function getJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`);
  } catch {
    throw new Error(UNREACHABLE_MESSAGE);
  }
  if (!response.ok) {
    throw new Error(`The API could not complete this request (${response.status}).`);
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
    throw new Error(
      "Cannot reach the API server. Check that it is running, then try scoring again.",
    );
  }
  if (!response.ok) {
    if (response.status === 503) {
      throw new Error(
        "Scoring is unavailable right now: the server cannot prepare the model. " +
          "Your profile was not scored.",
      );
    }
    if (response.status === 422) {
      throw new Error(
        "The server did not accept some inputs. Check the hint under each field and try again.",
      );
    }
    throw new Error(
      `Scoring failed (${response.status}). Your profile was not scored.`,
    );
  }
  return (await response.json()) as PredictResponse;
}
