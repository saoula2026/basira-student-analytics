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
import { detectorLabel, fmt, fmtInt, modelLabel, num, percent } from "../format";
import { usePreferences } from "../preferences";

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
  const { t } = usePreferences();
  const perf = t.performance;
  const cols = perf.columns;
  const metricColumns: Column[] = [
    { key: "model", label: cols.model },
    {
      key: "macro_f1",
      label: cols.macroF1CI,
      numeric: true,
      render: (row) => <ConfidenceInterval row={row} metric="macro_f1" />,
    },
    {
      key: "pr_auc",
      label: cols.prAucCI,
      numeric: true,
      render: (row) => <ConfidenceInterval row={row} metric="pr_auc" />,
    },
    {
      key: "roc_auc",
      label: cols.rocAuc,
      numeric: true,
      render: (row) => fmt(num(row, "roc_auc")),
    },
    {
      key: "recall_pos",
      label: cols.dropoutRecall,
      numeric: true,
      render: (row) => fmt(num(row, "recall_pos")),
    },
    {
      key: "fit_seconds",
      label: cols.fitS,
      numeric: true,
      render: (row) => fmt(num(row, "fit_seconds"), 3),
    },
  ];
  const baseline = frontier.filter((row) => row["variant"] === "baseline");
  const selectedName = String(
    baseline.find((row) => row["selected"] === true)?.["model"] ?? "",
  );

  const frontierColumns: Column[] = [
    { key: "model", label: cols.model },
    {
      key: "cv_macro_f1_mean",
      label: cols.cvMacroF1,
      numeric: true,
      render: (row) => fmt(num(row, "cv_macro_f1_mean")),
    },
    {
      key: "cv_macro_f1_std",
      label: cols.cvStd,
      numeric: true,
      render: (row) => fmt(num(row, "cv_macro_f1_std")),
    },
    {
      key: "fit_seconds",
      label: cols.fitS,
      numeric: true,
      render: (row) => fmt(num(row, "fit_seconds")),
    },
    {
      key: "model_size",
      label: cols.parameters,
      numeric: true,
      render: (row) => fmtInt(row["model_size"]),
    },
    {
      key: "cost_1",
      label: cols.cost11,
      numeric: true,
      render: (row) => fmt(num(row, "cost_1")),
    },
    {
      key: "cost_10",
      label: cols.cost101,
      numeric: true,
      render: (row) => fmt(num(row, "cost_10")),
    },
    {
      key: "selected",
      label: cols.rule,
      render: (row) =>
        row["selected"] === true ? (
          <span className="chip chip-good">{perf.selectedChip}</span>
        ) : (
          <span className="muted-dash">—</span>
        ),
    },
  ];

  const costColumns: Column[] = [
    { key: "model", label: cols.model },
    { key: "ratio", label: cols.fnfp, numeric: true, render: (row) => `${fmtInt(row["ratio"])}:1` },
    {
      key: "cost_per_1000",
      label: cols.costPer1000,
      numeric: true,
      render: (row) => fmt(num(row, "cost_per_1000")),
    },
  ];

  const outlierColumns: Column[] = [
    { key: "model", label: cols.model },
    {
      key: "detector",
      label: cols.policy,
      render: (row) => perf.detectors[String(row["detector"])] ?? detectorLabel(String(row["detector"])),
    },
    {
      key: "macro_f1_mean",
      label: cols.cvMacroF1,
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1_mean")),
    },
    {
      key: "macro_f1_std",
      label: cols.std,
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1_std")),
    },
    {
      key: "removed_fraction",
      label: cols.removed,
      numeric: true,
      render: (row) => percent(num(row, "removed_fraction")),
    },
  ];

  const transferColumns: Column[] = [
    {
      key: "scenario",
      label: cols.scenario,
      render: (row) => {
        const raw = String(row["scenario"]);
        const sensitivity = raw.endsWith("_sensitivity");
        const base = sensitivity ? raw.slice(0, -"_sensitivity".length) : raw;
        const [source, target] = base.split("_to_");
        return perf.scenarioText(source ?? raw, target ?? "", sensitivity);
      },
    },
    {
      key: "source",
      label: cols.train,
      render: (row) => String(row["source"]).toUpperCase(),
    },
    {
      key: "target",
      label: cols.test,
      render: (row) => String(row["target"]).toUpperCase(),
    },
    {
      key: "macro_f1",
      label: cols.macroF1,
      numeric: true,
      render: (row) => fmt(num(row, "macro_f1")),
    },
    {
      key: "pr_auc",
      label: cols.prAuc,
      numeric: true,
      render: (row) => fmt(num(row, "pr_auc")),
    },
    {
      key: "roc_auc",
      label: cols.rocAuc,
      numeric: true,
      render: (row) => fmt(num(row, "roc_auc")),
    },
  ];

  return (
    <>
      <nav className="jump-nav" aria-label={perf.jumpAria}>
        <a href="#metrics">{perf.jumpMetrics}</a>
        <a href="#cost">{perf.jumpCost}</a>
        <a href="#rq1">{perf.jumpRq1}</a>
        <a href="#rq2">{perf.jumpRq2}</a>
      </nav>

      {error ? (
        <ErrorBox
          title={perf.errorTitle}
          message={error}
          hint={perf.errorHint}
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        id="metrics"
        eyebrow={perf.metricsEyebrow}
        title={perf.metricsTitle}
        description={perf.metricsDescription}
      >
        {loading && models.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            caption={perf.metricsCaption}
            columns={metricColumns}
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
        title={perf.costTitle}
        description={perf.costDescription}
      >
        {loading && costs.length === 0 ? (
          <Skeleton lines={6} />
        ) : (
          <CostChart costs={costs} />
        )}

        <DataTable
          caption={perf.frontierCaption}
          columns={frontierColumns}
          rows={baseline.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          rowClassName={(row) =>
            String(row["model"]) === modelLabel(selectedName) ? "row-selected" : undefined
          }
        />
        <p className="table-note">{perf.costNote}</p>

        <details className="table-disclosure">
          <summary>{perf.showAllRatios}</summary>
          <DataTable
            caption={perf.costTableCaption}
            columns={costColumns}
            rows={costs.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        </details>
      </Panel>

      <Panel
        id="rq1"
        eyebrow="RQ1"
        title={perf.rq1Title}
        description={perf.rq1Description}
      >
        {loading && outliers.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            columns={outlierColumns}
            rows={outliers.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        )}
        <p className="table-note">{perf.rq1Note}</p>
      </Panel>

      <Panel
        id="rq2"
        eyebrow="RQ2"
        title={perf.rq2Title}
        description={perf.rq2Description}
      >
        {loading && transfer.length === 0 ? (
          <Skeleton lines={5} />
        ) : (
          <DataTable
            caption={perf.rq2Caption}
            columns={transferColumns}
            rows={transfer.map((row) => ({ ...row }))}
          />
        )}
        <p className="table-note">
          {perf.rq2NoteBefore} <code>Fail</code> {perf.rq2NoteAfter}
        </p>
      </Panel>

      <Caveat title={perf.caveatTitle}>{perf.caveatBody}</Caveat>
    </>
  );
}
