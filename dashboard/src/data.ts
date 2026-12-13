import { useCallback, useEffect, useState } from "react";
import {
  getCases,
  getCosts,
  getFairness,
  getFrontier,
  getOutliers,
  getPerformanceModels,
  getShapImportance,
  getShapStability,
  getSummary,
  getTransfer,
  type Row,
  type Summary,
} from "./api";

export interface DashboardData {
  summary: Summary | null;
  models: Row[];
  costs: Row[];
  frontier: Row[];
  outliers: Row[];
  transfer: Row[];
  importance: Row[];
  stability: Row[];
  cases: Row[];
  fairness: Row[];
}

export type DataKey = keyof DashboardData;
export type DashboardErrors = Partial<Record<DataKey, string>>;

const EMPTY_DATA: DashboardData = {
  summary: null,
  models: [],
  costs: [],
  frontier: [],
  outliers: [],
  transfer: [],
  importance: [],
  stability: [],
  cases: [],
  fairness: [],
};

function errorMessage(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason);
}

/**
 * Loads every dashboard table independently.
 *
 * `Promise.allSettled` is deliberate: one failed endpoint must not blank the
 * whole dashboard, which is what the previous `Promise.all` implementation did.
 */
export function useDashboardData(): {
  data: DashboardData;
  errors: DashboardErrors;
  loading: boolean;
  reload: () => void;
} {
  const [data, setData] = useState<DashboardData>(EMPTY_DATA);
  const [errors, setErrors] = useState<DashboardErrors>({});
  const [loading, setLoading] = useState(true);

  const reload = useCallback(async () => {
    setLoading(true);
    const results = await Promise.allSettled([
      getSummary(),
      getPerformanceModels(),
      getCosts(),
      getFrontier(),
      getOutliers(),
      getTransfer(),
      getShapImportance(),
      getShapStability(),
      getCases(),
      getFairness(),
    ]);
    const [summary, models, costs, frontier, outliers, transfer, importance, stability, cases, fairness] =
      results;
    const nextErrors: DashboardErrors = {};
    const update: Partial<DashboardData> = {};

    if (summary.status === "fulfilled") update.summary = summary.value;
    else nextErrors.summary = errorMessage(summary.reason);
    if (models.status === "fulfilled") update.models = models.value;
    else nextErrors.models = errorMessage(models.reason);
    if (costs.status === "fulfilled") update.costs = costs.value;
    else nextErrors.costs = errorMessage(costs.reason);
    if (frontier.status === "fulfilled") update.frontier = frontier.value;
    else nextErrors.frontier = errorMessage(frontier.reason);
    if (outliers.status === "fulfilled") update.outliers = outliers.value;
    else nextErrors.outliers = errorMessage(outliers.reason);
    if (transfer.status === "fulfilled") update.transfer = transfer.value;
    else nextErrors.transfer = errorMessage(transfer.reason);
    if (importance.status === "fulfilled") update.importance = importance.value;
    else nextErrors.importance = errorMessage(importance.reason);
    if (stability.status === "fulfilled") update.stability = stability.value;
    else nextErrors.stability = errorMessage(stability.reason);
    if (cases.status === "fulfilled") update.cases = cases.value;
    else nextErrors.cases = errorMessage(cases.reason);
    if (fairness.status === "fulfilled") update.fairness = fairness.value;
    else nextErrors.fairness = errorMessage(fairness.reason);

    setData((previous) => ({ ...previous, ...update }));
    setErrors(nextErrors);
    setLoading(false);
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { data, errors, loading, reload };
}
