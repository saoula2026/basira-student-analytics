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
import { caseCategoryLabel, fmt, modelLabel, num } from "../format";
import { usePreferences } from "../preferences";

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
  const { t, lang } = usePreferences();
  const ex = t.explanations;
  const featureText = (name: string) =>
    lang === "ar" ? (t.features[name]?.label ?? name) : name;
  const categoryText = (raw: string) =>
    ex.caseCategories[raw] ?? caseCategoryLabel(raw);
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
    { key: "model", label: ex.columns.model },
    { key: "seed_a", label: ex.columns.seedA, numeric: true, render: (row) => fmt(row["seed_a"], 0) },
    { key: "seed_b", label: ex.columns.seedB, numeric: true, render: (row) => fmt(row["seed_b"], 0) },
    {
      key: "spearman",
      label: ex.columns.spearman,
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
          title={ex.errorTitle}
          message={error}
          hint={ex.errorHint}
          onRetry={onRetry}
        />
      ) : null}

      <Panel
        eyebrow={ex.globalEyebrow}
        title={ex.globalTitle}
        description={ex.globalDescription}
        actions={
          modelNames.length > 0 ? (
            <label className="select-field">
              <span>{ex.modelSelectLabel}</span>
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
          <EmptyNote>{ex.emptyGlobal}</EmptyNote>
        ) : (
          <>
            {top.map((row) => (
              <BarRow
                key={String(row["feature"])}
                label={featureText(String(row["feature"]))}
                value={num(row, "mean_abs_shap")}
                max={maxTop}
              />
            ))}
            <p className="table-note">{ex.topNote}</p>
          </>
        )}
      </Panel>

      <Panel
        eyebrow={ex.stabilityEyebrow}
        title={ex.stabilityTitle}
        description={ex.stabilityDescription}
      >
        {loading && stability.length === 0 ? (
          <Skeleton lines={4} />
        ) : (
          <DataTable
            caption={ex.stabilityCaption}
            columns={stabilityColumns}
            rows={stability.map((row) => ({ ...row, model: modelLabel(String(row["model"])) }))}
          />
        )}
      </Panel>

      <Panel
        eyebrow={ex.localEyebrow}
        title={ex.localTitle}
        description={ex.localDescription}
        actions={
          caseLabels.length > 0 ? (
            <label className="select-field">
              <span>{ex.caseSelectLabel}</span>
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
                      {`${categoryText(String(row["category"]))} · ${ex.testRow(String(row["test_position"]))}`}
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
          <p className="empty-note">{ex.noCases}</p>
        ) : (
          <>
            <div className="case-meta">
              <span className="chip">{categoryText(String(caseMeta["category"]))}</span>
              <span className="chip chip-quiet">
                {ex.testRow(String(caseMeta["test_position"]))}
              </span>
              <span className="chip chip-quiet">
                {modelLabel(activeCase.split(" — ")[0] ?? "")}
              </span>
            </div>
            <div className="signed-legend" aria-hidden="true">
              <span>
                <span className="legend-swatch danger" /> {ex.pushesUp}
              </span>
              <span>
                <span className="legend-swatch brand" /> {ex.pushesDown}
              </span>
            </div>
            {drivers.map((row) => (
              <SignedBar
                key={String(row["feature"])}
                label={featureText(String(row["feature"]))}
                value={num(row, "contribution")}
                maxAbs={maxAbs}
              />
            ))}
            <p className="table-note">{ex.casesNote}</p>
          </>
        )}
      </Panel>

      <Caveat title={ex.caveatTitle}>{ex.caveatBody}</Caveat>
    </>
  );
}
