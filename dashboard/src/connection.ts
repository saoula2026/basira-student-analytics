/**
 * PIPELINE POSITION — read this before touching API-status behaviour.
 *
 *   api.ts            transport only: fetch + plain-language error mapping
 *     -> data.ts      useDashboardData: fires all report-endpoint requests
 *                     in parallel and records per-endpoint results/errors
 *     -> connection.ts  ★ THIS FILE ★ pure derivation of connection state
 *     -> App.tsx      renders the status pill / retry / offline banner and
 *                     passes `ready` + `unreachable` down to Predict
 *     -> Predict.tsx  shows unreachable vs unavailable notices accordingly
 *
 * WHAT THIS LAYER DOES
 * Turns the data hook's raw outputs (loading flag, per-endpoint error keys,
 * summary presence + `prediction_ready`) into ONE explicit status object:
 * the top-bar pill kind/label/tone, whether a Retry action helps, and the
 * predictor availability handed to Predict. It performs no fetching and
 * calls no endpoint itself — notably it does not call `/health`; the
 * summary payload already carries `prediction_ready`.
 *
 * WHY THIS LAYER EXISTS
 * Before Part 2, a failed summary request was collapsed into
 * "predictor unavailable", so Predict wrongly told users the API was
 * running but its local dataset/packages were missing. Keeping the
 * derivation in one pure, named place makes the two states impossible to
 * conflate by accident, keeps the thresholds/labels in a single auditable
 * spot, and lets the behaviour be guarded by tests without a browser.
 * Part 3 (RTL/dark mode) should consume `ConnectionStatus` as-is rather
 * than re-deriving status inside translated/styled components.
 */

export type ConnectionKind = "checking" | "connected" | "partial" | "unreachable";

export type PredictorAvailability = "checking" | "ready" | "unavailable";

/** Mirrors the `Tone` union in components.tsx without importing UI code. */
export type ConnectionTone = "ok" | "warn" | "bad" | "neutral";

export interface ConnectionStatus {
  /** Overall API connection kind shown by the top status pill. */
  kind: ConnectionKind;
  pillLabel: string;
  pillTone: ConnectionTone;
  /** Number of failed report endpoints (of the ten the hook loads). */
  failedCount: number;
  /** True only when everything loaded and nothing failed. */
  showRetry: boolean;
  /**
   * Predictor availability for Predict. "unavailable" here means the
   * server WAS reached (summary loaded, `prediction_ready` false) — pair
   * with `unreachable` below so the two cases are never conflated.
   */
  predictor: PredictorAvailability;
  /**
   * True when the summary request itself failed: the API cannot be
   * reached, so predictor availability is genuinely unknown.
   */
  unreachable: boolean;
}

export interface ConnectionInput {
  loading: boolean;
  failedCount: number;
  hasSummary: boolean;
  summaryError: string | undefined;
  /** `summary.prediction_ready` when a summary is present, else null. */
  summaryReady: boolean | null;
}

/** Majority-failure threshold: at least half of the ten endpoints down
 * is presented as "unreachable" rather than a partial outage. */
const UNREACHABLE_THRESHOLD = 5;

export function deriveConnectionStatus(input: ConnectionInput): ConnectionStatus {
  const { loading, failedCount, hasSummary, summaryError, summaryReady } = input;

  const kind: ConnectionKind = loading
    ? "checking"
    : failedCount >= UNREACHABLE_THRESHOLD
      ? "unreachable"
      : failedCount > 0
        ? "partial"
        : "connected";

  const pill: { pillLabel: string; pillTone: ConnectionTone } =
    kind === "checking"
      ? { pillLabel: "Connecting…", pillTone: "neutral" }
      : kind === "unreachable"
        ? { pillLabel: "API unreachable", pillTone: "bad" }
        : kind === "partial"
          ? {
              pillLabel: `${failedCount} endpoint${failedCount === 1 ? "" : "s"} unavailable`,
              pillTone: "warn",
            }
          : { pillLabel: "API connected", pillTone: "ok" };

  const predictor: PredictorAvailability = hasSummary
    ? summaryReady === true
      ? "ready"
      : "unavailable"
    : summaryError !== undefined
      ? "unavailable"
      : "checking";

  return {
    kind,
    ...pill,
    failedCount,
    showRetry: failedCount > 0 && !loading,
    predictor,
    unreachable: !loading && !hasSummary && Boolean(summaryError),
  };
}
