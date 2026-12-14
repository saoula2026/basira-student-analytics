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
  localizedApiError,
} from "./api";
import { usePreferences } from "./preferences";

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

function errorMessage(reason: unknown, apiErrors: Parameters<typeof localizedApiError>[1]): string {
  return localizedApiError(reason, apiErrors);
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
  const { t } = usePreferences();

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
    else nextErrors.summary = errorMessage(summary.reason, t.apiErrors);
    if (models.status === "fulfilled") update.models = models.value;
    else nextErrors.models = errorMessage(models.reason, t.apiErrors);
    if (costs.status === "fulfilled") update.costs = costs.value;
    else nextErrors.costs = errorMessage(costs.reason, t.apiErrors);
    if (frontier.status === "fulfilled") update.frontier = frontier.value;
    else nextErrors.frontier = errorMessage(frontier.reason, t.apiErrors);
    if (outliers.status === "fulfilled") update.outliers = outliers.value;
    else nextErrors.outliers = errorMessage(outliers.reason, t.apiErrors);
    if (transfer.status === "fulfilled") update.transfer = transfer.value;
    else nextErrors.transfer = errorMessage(transfer.reason, t.apiErrors);
    if (importance.status === "fulfilled") update.importance = importance.value;
    else nextErrors.importance = errorMessage(importance.reason, t.apiErrors);
    if (stability.status === "fulfilled") update.stability = stability.value;
    else nextErrors.stability = errorMessage(stability.reason, t.apiErrors);
    if (cases.status === "fulfilled") update.cases = cases.value;
    else nextErrors.cases = errorMessage(cases.reason, t.apiErrors);
    if (fairness.status === "fulfilled") update.fairness = fairness.value;
    else nextErrors.fairness = errorMessage(fairness.reason, t.apiErrors);

    setData((previous) => ({ ...previous, ...update }));
    setErrors(nextErrors);
    setLoading(false);
  }, [t]);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { data, errors, loading, reload };
}
