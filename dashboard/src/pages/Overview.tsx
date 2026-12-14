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

const FINDINGS = [
  {
    tag: "RQ1",
    title: "Outliers do not need removing",
    body: "Isolation Forest and PCA + DBSCAN removal stay within fold noise (Δ macro-F1 ≤ 0.001). Flag at-risk rows; do not delete them by default.",
  },
  {
    tag: "RQ2",
    title: "Transfer drops, so no merge",
    body: "Cross-dataset macro-F1 is 0.802 (UCI → OULAD) and 0.770 (OULAD → UCI), vs 0.824 / 0.815 within dataset. Evaluated across, never merged.",
  },
  {
    tag: "RQ3",
    title: "Complexity buys no clear gain",
    body: "The cheapest eligible model — Logistic Regression — wins under the 1-standard-deviation rule. The cost frontier is shown on the Performance tab.",
  },
  {
    tag: "RQ4 / RQ5",
    title: "Explanations are stable, not causal",
    body: "First-semester approved units dominate SHAP rankings across refit seeds. Explanations prompt human review; they do not prove what causes dropout.",
  },
];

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
  const baseline = frontier.filter((row) => row["variant"] === "baseline");
  const selected = baseline.find((row) => row["selected"] === true);
  const scholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "1",
  );
  const nonScholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "0",
  );

  const columns: Column[] = [
    { key: "attribute", label: "Attribute" },
    { key: "group", label: "Group" },
    { key: "n", label: "n", numeric: true, format: "int" },
    {
      key: "prevalence",
      label: "Prevalence",
      numeric: true,
      render: (row) => percent(num(row, "prevalence")),
    },
    {
      key: "precision_pos",
      label: "Precision",
      numeric: true,
      render: (row) => fmt(num(row, "precision_pos")),
    },
    {
      key: "recall_pos",
      label: "Recall",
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
      <section className="stat-grid" aria-label="Key study indicators">
        <StatCard
          icon="layers"
          label="Selected model (RQ3)"
          value={summary ? modelLabel(summary.selected_model) : "—"}
          sub={
            selected
              ? `${fmtInt(selected["model_size"])} parameters · ${fmt(selected["fit_seconds"])} s fit`
              : "Cost-aware 1-std rule"
          }
          loading={loading && !summary}
        />
        <StatCard
          icon="gauge"
          label="CV macro-F1"
          value={fmt(summary?.cv_macro_f1_mean)}
          sub="3×5 repeated stratified CV, train only"
          loading={loading && !summary}
        />
        <StatCard
          icon="target"
          label="Test macro-F1"
          value={fmt(summary?.test_macro_f1)}
          sub="Held-back test students · 50% cutoff"
          loading={loading && !summary}
        />
        <StatCard
          icon="pulse"
          label="Predictor"
          value={
            loading && !summary
              ? "Checking…"
              : summary?.prediction_ready
                ? "Ready"
                : "Unavailable"
          }
          sub={
            summary?.prediction_ready
              ? "Scoring model available on this server"
              : "Scoring model not available on this server"
          }
          tone={summary?.prediction_ready ? "ok" : "warn"}
          loading={loading && !summary}
        />
      </section>

      {error ? (
        <ErrorBox
          title="Summary unavailable"
          message={error}
          hint="The page needs the API for summary and fairness data. Start it with make api, then retry."
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        eyebrow="Research questions"
        title="What the study found"
        description="Four results from Phases 2–3, each tied to a report table you can inspect."
      >
        <div className="finding-grid">
          {FINDINGS.map((finding) => (
            <article className="finding-card" key={finding.tag}>
              <span className="chip">{finding.tag}</span>
              <h3>{finding.title}</h3>
              <p>{finding.body}</p>
            </article>
          ))}
        </div>
      </Panel>

      <Panel
        eyebrow="Fairness screen"
        title="Subgroup recall is not uniform"
        description="Each training student's score came from a model that had not trained on that student, using a 50% cutoff. Screening only — not a fairness certification."
        actions={
          scholarship && nonScholarship ? (
            <span className="flag-badge">Scholarship gap flagged</span>
          ) : undefined
        }
      >
        {scholarship && nonScholarship ? (
          <div className="fairness-callout" role="note">
            <div>
              <span className="callout-label">Dropout recall · scholarship holders</span>
              <strong className="callout-value">
                {percent(num(scholarship, "recall_pos"))}
              </strong>
              <span className="callout-context">
                vs {percent(num(nonScholarship, "recall_pos"))} for non-holders
              </span>
            </div>
            <p>
              The model misses more scholarship-holding dropouts at the 50% cutoff. This is a
              screening finding from the training-student check above; it does not justify
              using different cutoffs for different groups or any automated action.
            </p>
          </div>
        ) : loading && fairness.length === 0 ? (
          <Skeleton lines={5} />
        ) : null}

        <DataTable
          caption="Dropout precision and recall by subgroup (training-student check, 50% cutoff)"
          columns={columns}
          rows={fairness.filter((row) => row["attribute"] !== "overall")}
          rowClassName={(row) =>
            row["attribute"] === "Scholarship holder" && String(row["group"]) === "1"
              ? "row-flagged"
              : undefined
          }
        />
        <p className="table-note">
          Group values are shown as stored in UCI #697; this demo does not redefine their
          semantics. The fairness runner suppresses groups with fewer than 30 rows or a single
          class. Gender coding is deliberately not labelled.
        </p>
      </Panel>

      <Caveat title="Scope.">
        Basira is a production-oriented research prototype. Scores are associational model
        outputs at the end-of-first-semester prediction point — not causal effects, not a
        fairness certificate, and not automated decisions about students.
      </Caveat>
    </>
  );
}
