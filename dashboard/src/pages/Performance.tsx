import type { Row } from "../api";
import {
  Caveat,
  CostChart,
  DataTable,
  ErrorBox,
  Panel,
  Skeleton,
  type Column,
} from "../components";
import {
  detectorLabel,
  fmt,
  fmtInt,
  modelLabel,
  num,
  percent,
  scenarioLabel,
} from "../format";

function ConfidenceInterval({ row, metric }: { row: Row; metric: string }) {
  const value = num(row, metric);
  const low = num(row, `${metric}_low`);
  const high = num(row, `${metric}_high`);
  return (
    <span className="ci-value">
      {fmt(value)}
      <span className="ci-range">
        [{fmt(low)}–{fmt(high)}]
      </span>
    </span>
  );
}

const METRIC_COLUMNS: Column[] = [
  { key: "model", label: "Model" },
  {
    key: "macro_f1",
    label: "Macro-F1 (95% CI)",
    numeric: true,
    render: (row) => <ConfidenceInterval row={row} metric="macro_f1" />,
  },
  {
    key: "pr_auc",
    label: "PR-AUC (95% CI)",
    numeric: true,
    render: (row) => <ConfidenceInterval row={row} metric="pr_auc" />,
  },
  {
    key: "roc_auc",
    label: "ROC-AUC",
    numeric: true,
    render: (row) => fmt(num(row, "roc_auc")),
  },
  {
    key: "recall_pos",
    label: "Dropout recall",
    numeric: true,
    render: (row) => fmt(num(row, "recall_pos")),
  },
  {
    key: "fit_seconds",
    label: "Fit (s)",
    numeric: true,
    render: (row) => fmt(num(row, "fit_seconds"), 3),
  },
];

export function Performance({
  models,
  costs,
  frontier,
  outliers,
  transfer,
  loading,
  error,
  onRetry,
}: {
  models: Row[];
  costs: Row[];
  frontier: Row[];
  outliers: Row[];
  transfer: Row[];
  loading: boolean;
  error?: string;
  onRetry: () => void;
}) {
  const baseline = frontier.filter((row) => row["variant"] === "baseline");
  const selectedName = String(
    baseline.find((row) => row["selected"] === true)?.["model"] ?? "",
  );

  const frontierColumns: Column[] = [
    { key: "model", label: "Model" },
    {
      key: "cv_macro_f1_mean",
      label: "CV macro-F1",
      numeric: true,
      render: (row) => fmt(num(row, "cv_macro_f1_mean")),
    },
    {
      key: "cv_macro_f1_std",
      label: "CV std",
      numeric: true,
      render: (row) => fmt(num(row, "cv_macro_f1_std")),
    },
    {
      key: "fit_seconds",
      label: "Fit (s)",
      numeric: true,
      render: (row) => fmt(num(row, "fit_seconds")),
    },
    {
      key: "model_size",
      label: "Parameters",
      numeric: true,
      render: (row) => fmtInt(row["model_size"]),
    },
    {
      key: "cost_1",
      label: "Cost 1:1",
      numeric: true,
      render: (row) => fmt(num(row, "cost_1")),
    },
    {
      key: "cost_10",
      label: "Cost 10:1",
      numeric: true,
      render: (row) => fmt(num(row, "cost_10")),
    },
    {
      key: "selected",
      label: "Rule",
      render: (row) =>
        row["selected"] === true ? (
          <span className="chip chip-good">Selected</span>
        ) : (
          <span className="muted-dash">—</span>
        ),
    },
  ];

  const costColumns: Column[] = [
    { key: "model", label: "Model" },
    { key: "ratio", label: "FN:FP", numeric: true, render: (row) => `${fmtInt(row["ratio"])}:1` },
    {
      key: "cost_per_1000",
      label: "Cost / 1,000",
      numeric: true,
      render: (row) => fmt(num(row, "cost_per_1000")),
    },
  ];

  const outlierColumns: Column[] = [
    { key: "model", label: "Model" },
    {
      key: "detector",
      label: "Policy",
      render: (row) => detectorLabel(String(row["detector"])),
    },
    {
      key: "macro_f1_mean",
      label: "CV macro-F1",
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1_mean")),
    },
    {
      key: "macro_f1_std",
      label: "Std",
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1_std")),
    },
    {
      key: "removed_fraction",
      label: "Removed",
      numeric: true,
      render: (row) => percent(num(row, "removed_fraction")),
    },
  ];

  const transferColumns: Column[] = [
    {
      key: "scenario",
      label: "Scenario",
      render: (row) => scenarioLabel(String(row["scenario"])),
    },
    {
      key: "source",
      label: "Train",
      render: (row) => String(row["source"]).toUpperCase(),
    },
    {
      key: "target",
      label: "Test",
      render: (row) => String(row["target"]).toUpperCase(),
    },
    {
      key: "macro_f1",
      label: "Macro-F1",
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1")),
    },
    {
      key: "pr_auc",
      label: "PR-AUC",
      numeric: true,
      render: (row) => fmt(num(row, "pr_auc")),
    },
    {
      key: "roc_auc",
      label: "ROC-AUC",
      numeric: true,
      render: (row) => fmt(num(row, "roc_auc")),
    },
  ];

  return (
    <>
      <nav className="jump-nav" aria-label="Performance sections">
        <a href="#metrics">Test metrics</a>
        <a href="#cost">Cost frontier</a>
        <a href="#rq1">RQ1 outliers</a>
        <a href="#rq2">RQ2 transfer</a>
      </nav>

      {error ? (
        <ErrorBox
          title="Some performance tables could not load"
          message={error}
          hint="Sections load independently, so any table above with data is current. Retry this page, or check the API logs for the failing endpoint."
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        id="metrics"
        eyebrow="Locked split"
        title="Test metrics"
        description="One evaluation per model on the Phase 2 test split. Bootstrap confidence intervals overlap, so this split cannot rank models decisively."
      >
        {loading && models.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            caption="Phase 2 test metrics (threshold 0.5)"
            columns={METRIC_COLUMNS}
            rows={models.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
            rowClassName={(row) =>
              String(row["model"]) === modelLabel(selectedName) ? "row-selected" : undefined
            }
          />
        )}
      </Panel>

      <Panel
        id="cost"
        eyebrow="RQ3"
        title="Cost frontier"
        description="Relative cost per 1,000 students for each false-negative : false-positive cost assumption (FP = 1). The crossover is the decision-relevant part."
      >
        {loading && costs.length === 0 ? (
          <Skeleton lines={6} />
        ) : (
          <CostChart costs={costs} />
        )}

        <DataTable
          caption="Cost-aware selection table (baseline variants)"
          columns={frontierColumns}
          rows={baseline.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          rowClassName={(row) =>
            String(row["model"]) === modelLabel(selectedName) ? "row-selected" : undefined
          }
        />
        <p className="table-note">
          Cheapest depends on the assumption: Random Forest at 1:1, Logistic Regression at ≥3:1.
          Costs are relative units, not money. The selected row is the cheapest model within one
          standard deviation of the best CV macro-F1.
        </p>

        <details className="table-disclosure">
          <summary>Show all FN:FP ratios</summary>
          <DataTable
            caption="Cost per 1,000 students for every ratio and baseline model"
            columns={costColumns}
            rows={costs.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        </details>
      </Panel>

      <Panel
        id="rq1"
        eyebrow="RQ1"
        title="Does outlier removal help?"
        description="Repeated-CV macro-F1 under no removal, Isolation Forest, and PCA + DBSCAN. Detectors are fitted inside each training fold."
      >
        {loading && outliers.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            columns={outlierColumns}
            rows={outliers.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        )}
        <p className="table-note">
          Every policy stays within fold noise (Δ macro-F1 ≤ 0.001). The honest conclusion is
          “no measured improvement from removal”; flagging at-risk rows is the safer default.
        </p>
      </Panel>

      <Panel
        id="rq2"
        eyebrow="RQ2"
        title="Does the model transfer across datasets?"
        description="Five harmonized features only; preprocessing is fitted on the source training split. UCI and OULAD were never merged."
      >
        {loading && transfer.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            caption="Within-dataset vs cross-dataset transfer (primary target)"
            columns={transferColumns}
            rows={transfer.map((row) => ({ ...row }))}
          />
        )}
        <p className="table-note">
          Transfer drops modestly (macro-F1 0.802 UCI → OULAD, 0.770 OULAD → UCI). Sensitivity
          rows change the OULAD <code>Fail</code> label handling; read them as a robustness check,
          not a second headline result.
        </p>
      </Panel>

      <Caveat title="How to read this tab.">
        Test metrics are one locked-split evaluation, not a ranking contest. CV stability and the
        cost assumption are the safer comparison. No number here is a causal effect.
      </Caveat>
    </>
  );
}
