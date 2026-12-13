import { useMemo, useState } from "react";
import type { Row } from "../api";
import {
  BarRow,
  Caveat,
  DataTable,
  ErrorBox,
  EmptyNote,
  MeterCell,
  Panel,
  SignedBar,
  Skeleton,
  type Column,
} from "../components";
import { caseCategoryLabel, caseOptionLabel, fmt, modelLabel, num } from "../format";

export function Explanations({
  importance,
  stability,
  cases,
  loading,
  error,
  onRetry,
}: {
  importance: Row[];
  stability: Row[];
  cases: Row[];
  loading: boolean;
  error?: string;
  onRetry: () => void;
}) {
  const modelNames = useMemo(
    () => [...new Set(importance.map((row) => String(row["model"])))],
    [importance],
  );
  const [model, setModel] = useState("logistic_regression");
  const activeModel = modelNames.includes(model) ? model : (modelNames[0] ?? model);

  const top = importance
    .filter((row) => String(row["model"]) === activeModel)
    .sort((a, b) => num(a, "rank") - num(b, "rank"))
    .slice(0, 12);
  const maxTop = top.reduce((max, row) => {
    const value = num(row, "mean_abs_shap");
    return Number.isFinite(value) ? Math.max(max, value) : max;
  }, 0);

  const caseLabels = useMemo(
    () => [...new Set(cases.map((row) => String(row["case_label"])))],
    [cases],
  );
  const [caseLabel, setCaseLabel] = useState("");
  const activeCase = caseLabels.includes(caseLabel) ? caseLabel : (caseLabels[0] ?? "");
  const drivers = cases
    .filter((row) => String(row["case_label"]) === activeCase)
    .sort((a, b) => num(a, "rank") - num(b, "rank"));
  const maxAbs = drivers.reduce((max, row) => {
    const value = Math.abs(num(row, "contribution"));
    return Number.isFinite(value) ? Math.max(max, value) : max;
  }, 0);
  const caseMeta = drivers[0];

  const stabilityColumns: Column[] = [
    { key: "model", label: "Model" },
    { key: "seed_a", label: "Seed A", numeric: true, render: (row) => fmt(row["seed_a"], 0) },
    { key: "seed_b", label: "Seed B", numeric: true, render: (row) => fmt(row["seed_b"], 0) },
    {
      key: "spearman",
      label: "Spearman rank correlation",
      numeric: true,
      render: (row) => {
        const value = num(row, "spearman");
        return <MeterCell value={value} tone={value >= 0.99 ? "good" : "brand"} />;
      },
    },
  ];

  return (
    <>
      {error ? (
        <ErrorBox
          title="Some explanation data could not load"
          message={error}
          hint="Sections load independently, so stability and local cases can still be current. Retry, or check the API logs for the failing endpoint."
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        eyebrow="RQ4 · global"
        title="What drives the model overall?"
        description="Mean absolute SHAP per original feature (one-hot columns are summed signed per student, then averaged). Magnitudes compare within a model, not across model families."
        actions={
          modelNames.length > 0 ? (
            <label className="select-field">
              <span>Model</span>
              <select value={activeModel} onChange={(event) => setModel(event.target.value)}>
                {modelNames.map((name) => (
                  <option key={name} value={name}>
                    {modelLabel(name)}
                  </option>
                ))}
              </select>
            </label>
          ) : undefined
        }
      >
        {loading && importance.length === 0 ? (
          <Skeleton lines={8} />
        ) : top.length === 0 ? (
          <EmptyNote>Global importance data is unavailable. Use Retry above.</EmptyNote>
        ) : (
          <>
            {top.map((row) => (
              <BarRow
                key={String(row["feature"])}
                label={String(row["feature"])}
                value={num(row, "mean_abs_shap")}
                max={maxTop}
              />
            ))}
            <p className="table-note">
              Top 12 features by mean |SHAP|. First-semester approved units dominate; that is a
              property of this fitted model at this prediction point, not a causal claim.
            </p>
          </>
        )}
      </Panel>

      <Panel
        eyebrow="RQ4 · stability"
        title="Do rankings survive refits?"
        description="Spearman correlation of global feature rankings between two refit seeds. Values near 1 mean the explanation is stable across reruns."
      >
        {loading && stability.length === 0 ? (
          <Skeleton lines={4} />
        ) : (
          <DataTable
            caption="Rank stability across refit seeds"
            columns={stabilityColumns}
            rows={stability.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        )}
      </Panel>

      <Panel
        eyebrow="RQ5 · local"
        title="Why did this case score the way it did?"
        description="Signed SHAP contributions for illustrative test cases, selected by fixed criteria. Positive bars push the dropout score up; negative bars push it down."
        actions={
          caseLabels.length > 0 ? (
            <label className="select-field">
              <span>Case</span>
              <select value={activeCase} onChange={(event) => setCaseLabel(event.target.value)}>
                {cases
                  .filter(
                    (row, index) =>
                      cases.findIndex(
                        (candidate) => candidate["case_label"] === row["case_label"],
                      ) === index,
                  )
                  .map((row) => (
                    <option key={String(row["case_label"])} value={String(row["case_label"])}>
                      {caseOptionLabel(String(row["category"]), row["test_position"])}
                    </option>
                  ))}
              </select>
            </label>
          ) : undefined
        }
      >
        {loading && cases.length === 0 ? (
          <Skeleton lines={8} />
        ) : drivers.length === 0 ? (
          <p className="empty-note">No local cases available from the API yet.</p>
        ) : (
          <>
            <div className="case-meta">
              <span className="chip">{caseCategoryLabel(String(caseMeta["category"]))}</span>
              <span className="chip chip-quiet">
                test row {String(caseMeta["test_position"])}
              </span>
              <span className="chip chip-quiet">
                {modelLabel(activeCase.split(" — ")[0] ?? "")}
              </span>
            </div>
            <div className="signed-legend" aria-hidden="true">
              <span>
                <span className="legend-swatch danger" /> pushes dropout up
              </span>
              <span>
                <span className="legend-swatch brand" /> pushes dropout down
              </span>
            </div>
            {drivers.map((row) => (
              <SignedBar
                key={String(row["feature"])}
                label={String(row["feature"])}
                value={num(row, "contribution")}
                maxAbs={maxAbs}
              />
            ))}
            <p className="table-note">
              Cases are extreme anecdotes chosen by fixed criteria — not a representative sample,
              and not evidence that changing a feature would change the outcome.
            </p>
          </>
        )}
      </Panel>

      <Caveat title="SHAP is not causality.">
        Explanations describe the fitted model, not the dropout process. Correlated
        first-semester variables share credit across models, and sensitive or proxy attributes
        must never be used to justify differential treatment.
      </Caveat>
    </>
  );
}
