import type { Row, Summary } from "../api";
import {
  Caveat,
  DataTable,
  ErrorBox,
  MeterCell,
  Panel,
  Skeleton,
  StatCard,
  type Column,
} from "../components";
import { fmt, fmtInt, modelLabel, num, percent } from "../format";
import { usePreferences } from "../preferences";

export function Overview({
  summary,
  fairness,
  frontier,
  loading,
  error,
  onRetry,
}: {
  summary: Summary | null;
  fairness: Row[];
  frontier: Row[];
  loading: boolean;
  error?: string;
  onRetry: () => void;
}) {
  const { t } = usePreferences();
  const ov = t.overview;
  const baseline = frontier.filter((row) => row["variant"] === "baseline");
  const selected = baseline.find((row) => row["selected"] === true);
  const scholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "1",
  );
  const nonScholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "0",
  );

  const columns: Column[] = [
    { key: "attribute", label: ov.fairnessColumns.attribute },
    { key: "group", label: ov.fairnessColumns.group },
    { key: "n", label: ov.fairnessColumns.n, numeric: true, format: "int" },
    {
      key: "prevalence",
      label: ov.fairnessColumns.prevalence,
      numeric: true,
      render: (row) => percent(num(row, "prevalence")),
    },
    {
      key: "precision_pos",
      label: ov.fairnessColumns.precision,
      numeric: true,
      render: (row) => fmt(num(row, "precision_pos")),
    },
    {
      key: "recall_pos",
      label: ov.fairnessColumns.recall,
      numeric: true,
      render: (row) => {
        const recall = num(row, "recall_pos");
        return (
          <MeterCell
            value={recall}
            tone={recall < 0.6 ? "danger" : recall < 0.8 ? "brand" : "good"}
          />
        );
      },
    },
  ];

  return (
    <>
      <section className="stat-grid" aria-label={ov.statsAria}>
        <StatCard
          icon="layers"
          label={ov.selectedModelLabel}
          value={summary ? modelLabel(summary.selected_model) : "—"}
          sub={
            selected
              ? ov.selectedSub(fmtInt(selected["model_size"]), fmt(selected["fit_seconds"]))
              : ov.costAwareRule
          }
          loading={loading && !summary}
        />
        <StatCard
          icon="gauge"
          label={ov.cvLabel}
          value={fmt(summary?.cv_macro_f1_mean)}
          sub={ov.cvSub}
          loading={loading && !summary}
        />
        <StatCard
          icon="target"
          label={ov.testLabel}
          value={fmt(summary?.test_macro_f1)}
          sub={ov.testSub}
          loading={loading && !summary}
        />
        <StatCard
          icon="pulse"
          label={ov.predictorLabel}
          value={
            loading && !summary
              ? ov.checking
              : summary?.prediction_ready
                ? ov.ready
                : ov.unavailable
          }
          sub={
            summary?.prediction_ready
              ? ov.predictorReadySub
              : ov.predictorUnavailableSub
          }
          tone={summary?.prediction_ready ? "ok" : "warn"}
          loading={loading && !summary}
        />
      </section>

      {error ? (
        <ErrorBox
          title={ov.summaryUnavailableTitle}
          message={error}
          hint={ov.summaryUnavailableHint}
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        eyebrow={ov.findingsEyebrow}
        title={ov.findingsTitle}
        description={ov.findingsDescription}
      >
        <div className="finding-grid">
          {ov.findings.map((finding) => (
            <article className="finding-card" key={finding.tag}>
              <span className="chip">{finding.tag}</span>
              <h3>{finding.title}</h3>
              <p>{finding.body}</p>
            </article>
          ))}
        </div>
      </Panel>

      <Panel
        eyebrow={ov.fairnessEyebrow}
        title={ov.fairnessTitle}
        description={ov.fairnessDescription}
        actions={
          scholarship && nonScholarship ? (
            <span className="flag-badge">{ov.scholarshipFlag}</span>
          ) : undefined
        }
      >
        {scholarship && nonScholarship ? (
          <div className="fairness-callout" role="note">
            <div>
              <span className="callout-label">{ov.calloutLabel}</span>
              <strong className="callout-value">
                {percent(num(scholarship, "recall_pos"))}
              </strong>
              <span className="callout-context">
                {ov.calloutVs(percent(num(nonScholarship, "recall_pos")))}
              </span>
            </div>
            <p>{ov.calloutBody}</p>
          </div>
        ) : loading && fairness.length === 0 ? (
          <Skeleton lines={5} />
        ) : null}

        <DataTable
          caption={ov.fairnessCaption}
          columns={columns}
          rows={fairness.filter((row) => row["attribute"] !== "overall")}
          rowClassName={(row) =>
            row["attribute"] === "Scholarship holder" && String(row["group"]) === "1"
              ? "row-flagged"
              : undefined
          }
        />
        <p className="table-note">{ov.tableNote}</p>
      </Panel>

      <Caveat title={ov.caveatTitle}>{ov.caveatBody}</Caveat>
    </>
  );
}
