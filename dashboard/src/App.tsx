import { useEffect, useMemo, useState } from "react";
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
  predict,
  type PredictResponse,
  type Row,
  type Summary,
} from "./api";
import {
  BarRow,
  Caveat,
  DataTable,
  ErrorBox,
  SignedBar,
  StatCard,
  fmt,
  fmtInt,
  num,
} from "./components";
import { FEATURES, PRESETS, demoProfile } from "./features";

type Tab = "overview" | "performance" | "shap" | "predict";

const MODEL_LABELS: Record<string, string> = {
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
};

function label(name: string): string {
  return MODEL_LABELS[name] ?? name.replace(/_/g, " ");
}

export default function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [models, setModels] = useState<Row[]>([]);
  const [costs, setCosts] = useState<Row[]>([]);
  const [frontier, setFrontier] = useState<Row[]>([]);
  const [outliers, setOutliers] = useState<Row[]>([]);
  const [transfer, setTransfer] = useState<Row[]>([]);
  const [importance, setImportance] = useState<Row[]>([]);
  const [stability, setStability] = useState<Row[]>([]);
  const [cases, setCases] = useState<Row[]>([]);
  const [fairness, setFairness] = useState<Row[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    Promise.all([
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
    ])
      .then(
        ([
          summaryData,
          modelsData,
          costsData,
          frontierData,
          outliersData,
          transferData,
          importanceData,
          stabilityData,
          casesData,
          fairnessData,
        ]) => {
          if (!alive) return;
          setSummary(summaryData);
          setModels(modelsData);
          setCosts(costsData);
          setFrontier(frontierData);
          setOutliers(outliersData);
          setTransfer(transferData);
          setImportance(importanceData);
          setStability(stabilityData);
          setCases(casesData);
          setFairness(fairnessData);
        },
      )
      .catch((err: unknown) => {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      alive = false;
    };
  }, []);

  const tabs: { id: Tab; label: string }[] = [
    { id: "overview", label: "Overview" },
    { id: "performance", label: "Performance & costs" },
    { id: "shap", label: "SHAP explorer" },
    { id: "predict", label: "Predict (demo)" },
  ];

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Basira — student analytics</h1>
          <p className="subtitle">
            Cost-aware, explainable dropout early warning at the end of the first
            semester.
          </p>
        </div>
        <span className="badge">production-oriented research prototype</span>
      </header>

      <nav className="tabs" aria-label="Dashboard sections">
        {tabs.map((t) => (
          <button
            key={t.id}
            className={tab === t.id ? "tab active" : "tab"}
            onClick={() => setTab(t.id)}
            type="button"
          >
            {t.label}
          </button>
        ))}
      </nav>

      {error ? <ErrorBox message={error} /> : null}

      {tab === "overview" && (
        <Overview summary={summary} fairness={fairness} frontier={frontier} />
      )}
      {tab === "performance" && (
        <Performance
          models={models}
          costs={costs}
          frontier={frontier}
          outliers={outliers}
          transfer={transfer}
        />
      )}
      {tab === "shap" && (
        <ShapExplorer importance={importance} stability={stability} cases={cases} />
      )}
      {tab === "predict" && <PredictPage ready={summary?.prediction_ready ?? false} />}
    </div>
  );
}

function Overview({
  summary,
  fairness,
  frontier,
}: {
  summary: Summary | null;
  fairness: Row[];
  frontier: Row[];
}) {
  const baseline = frontier.filter((r) => r["variant"] === "baseline");
  const selected = baseline.find((r) => r["selected"] === true);
  return (
    <main>
      <section className="cards">
        <StatCard
          label="Selected model (RQ3 rule)"
          value={summary ? label(summary.selected_model) : "—"}
          sub={
            selected
              ? `size ${fmtInt(selected["model_size"])} · fit ${fmt(selected["fit_seconds"])}s`
              : undefined
          }
        />
        <StatCard
          label="CV macro-F1 (selected)"
          value={fmt(summary?.cv_macro_f1_mean)}
          sub="3×5 repeated stratified CV, train only"
        />
        <StatCard
          label="Test macro-F1 (selected)"
          value={fmt(summary?.test_macro_f1)}
          sub="locked Phase 2 test split, threshold 0.5"
        />
        <StatCard
          label="Predictor"
          value={summary?.prediction_ready ? "Ready" : "Unavailable"}
          sub="needs local UCI CSV + ml extra"
        />
      </section>

      <section className="panel">
        <h2>Headline findings</h2>
        <ul className="findings">
          <li>
            <strong>RQ1:</strong> outlier removal (Isolation Forest, PCA+DBSCAN) does not
            improve performance beyond fold noise — flag, do not remove by default.
          </li>
          <li>
            <strong>RQ2:</strong> cross-dataset transfer drops modestly (UCI→OULAD macro-F1
            0.802, OULAD→UCI 0.770 vs within-dataset 0.824/0.815). Datasets were evaluated
            across, never merged.
          </li>
          <li>
            <strong>RQ3:</strong> complexity buys no clear gain — the cheapest eligible model
            (Logistic Regression) is selected under the 1-std rule.
          </li>
          <li>
            <strong>RQ4/RQ5:</strong> first-semester approved units dominate SHAP rankings
            (stable across refit seeds). Explanations support human review prompts, not causal
            interventions.
          </li>
        </ul>
      </section>

      <section className="panel">
        <h2>Fairness screening (train out-of-fold)</h2>
        <p className="muted">
          Screening diagnostic only — not a fairness certification. Note the scholarship-holder
          recall gap; see the Phase 4 fairness report before any operational use.
        </p>
        <DataTable
          caption="Dropout recall/precision by subgroup (threshold 0.5, train OOF)"
          columns={[
            { key: "attribute", label: "Attribute" },
            { key: "group", label: "Group" },
            { key: "n", label: "n", format: "int" },
            { key: "prevalence", label: "Prevalence" },
            { key: "precision_pos", label: "Precision" },
            { key: "recall_pos", label: "Recall" },
          ]}
          rows={fairness.filter((r) => r["attribute"] !== "overall")}
        />
      </section>

      <Caveat>
        Basira is a research prototype. Scores are associational model outputs at the
        end-of-first-semester prediction point — not causal effects and not automated
        decisions about students.
      </Caveat>
    </main>
  );
}

function Performance({
  models,
  costs,
  frontier,
  outliers,
  transfer,
}: {
  models: Row[];
  costs: Row[];
  frontier: Row[];
  outliers: Row[];
  transfer: Row[];
}) {
  const baseline = frontier.filter((r) => r["variant"] === "baseline");
  const maxCost10 = baseline.reduce((m, r) => {
    const value = num(r, "cost_10");
    return Number.isFinite(value) ? Math.max(m, value) : m;
  }, 0);
  return (
    <main>
      <section className="panel">
        <h2>Phase 2 test metrics (locked split, threshold 0.5)</h2>
        <DataTable
          columns={[
            { key: "model", label: "Model" },
            { key: "macro_f1", label: "Macro-F1" },
            { key: "pr_auc", label: "PR-AUC" },
            { key: "roc_auc", label: "ROC-AUC" },
            { key: "recall_pos", label: "Recall (dropout)" },
            { key: "fit_seconds", label: "Fit (s)" },
          ]}
          rows={models.map((r) => ({ ...r, model: label(String(r["model"])) }))}
        />
        <p className="muted">
          Bootstrap CIs overlap across models — the test split cannot rank them decisively.
          CV stability and cost views below are the safer comparison.
        </p>
      </section>

      <section className="panel">
        <h2>Cost frontier (RQ3)</h2>
        <DataTable
          columns={[
            { key: "model", label: "Model" },
            { key: "cv_macro_f1_mean", label: "CV macro-F1" },
            { key: "cv_macro_f1_std", label: "CV std" },
            { key: "fit_seconds", label: "Fit (s)" },
            { key: "model_size", label: "Size", format: "int" },
            { key: "cost_1", label: "Cost 1:1" },
            { key: "cost_10", label: "Cost 10:1" },
            { key: "selected", label: "Selected" },
          ]}
          rows={baseline.map((r) => ({ ...r, model: label(String(r["model"])) }))}
        />
        <h3>Cost per 1,000 at FN:FP = 10:1</h3>
        {baseline.map((r) => (
          <BarRow
            key={String(r["model"])}
            label={label(String(r["model"]))}
            value={num(r, "cost_10")}
            max={maxCost10}
          />
        ))}
        <p className="muted">
          Relative units (FP = 1), not money. Cheapest depends on the FN:FP assumption:
          Random Forest at 1:1, Logistic Regression at ≥3:1.
        </p>
        <DataTable
          caption="All FN:FP ratios (Phase 2 test costs)"
          columns={[
            { key: "model", label: "Model" },
            { key: "ratio", label: "FN:FP" },
            { key: "cost_per_1000", label: "Cost / 1,000" },
          ]}
          rows={costs.map((r) => ({ ...r, model: label(String(r["model"])) }))}
        />
      </section>

      <section className="panel">
        <h2>RQ1 — outlier policies (repeated CV)</h2>
        <DataTable
          columns={[
            { key: "model", label: "Model" },
            { key: "detector", label: "Policy" },
            { key: "macro_f1_mean", label: "Macro-F1" },
            { key: "macro_f1_std", label: "Std" },
            { key: "removed_fraction", label: "Removed" },
          ]}
          rows={outliers.map((r) => ({ ...r, model: label(String(r["model"])) }))}
        />
      </section>

      <section className="panel">
        <h2>RQ2 — cross-dataset transfer (5 harmonized features)</h2>
        <DataTable
          columns={[
            { key: "scenario", label: "Scenario" },
            { key: "source", label: "Train" },
            { key: "target", label: "Test" },
            { key: "macro_f1", label: "Macro-F1" },
            { key: "pr_auc", label: "PR-AUC" },
            { key: "roc_auc", label: "ROC-AUC" },
          ]}
          rows={transfer}
        />
      </section>
    </main>
  );
}

function ShapExplorer({
  importance,
  stability,
  cases,
}: {
  importance: Row[];
  stability: Row[];
  cases: Row[];
}) {
  const modelNames = useMemo(
    () => [...new Set(importance.map((r) => String(r["model"])))],
    [importance],
  );
  const [model, setModel] = useState("logistic_regression");
  const activeModel = modelNames.includes(model) ? model : (modelNames[0] ?? model);
  const top = importance
    .filter((r) => String(r["model"]) === activeModel)
    .sort((a, b) => num(a, "rank") - num(b, "rank"))
    .slice(0, 12);
  const maxTop = top.reduce((m, r) => {
    const value = num(r, "mean_abs_shap");
    return Number.isFinite(value) ? Math.max(m, value) : m;
  }, 0);

  const caseLabels = useMemo(
    () => [...new Set(cases.map((r) => String(r["case_label"])))],
    [cases],
  );
  const [caseLabel, setCaseLabel] = useState("");
  const activeCase = caseLabels.includes(caseLabel)
    ? caseLabel
    : (caseLabels[0] ?? "");
  const drivers = cases
    .filter((r) => String(r["case_label"]) === activeCase)
    .sort((a, b) => num(a, "rank") - num(b, "rank"));
  const maxAbs = drivers.reduce((m, r) => {
    const value = Math.abs(num(r, "contribution"));
    return Number.isFinite(value) ? Math.max(m, value) : m;
  }, 0);

  return (
    <main>
      <section className="panel">
        <h2>Global importance</h2>
        <p className="muted">
          Mean absolute SHAP per original feature (one-hot columns summed signed per student,
          then averaged). Magnitudes are comparable within a model, not across model families.
        </p>
        <label className="field-inline">
          Model{" "}
          <select value={activeModel} onChange={(e) => setModel(e.target.value)}>
            {modelNames.map((m) => (
              <option key={m} value={m}>
                {label(m)}
              </option>
            ))}
          </select>
        </label>
        {top.map((r) => (
          <BarRow
            key={String(r["feature"])}
            label={String(r["feature"])}
            value={num(r, "mean_abs_shap")}
            max={maxTop}
          />
        ))}
      </section>

      <section className="panel">
        <h2>Ranking stability across refit seeds</h2>
        <DataTable
          columns={[
            { key: "model", label: "Model" },
            { key: "seed_a", label: "Seed A" },
            { key: "seed_b", label: "Seed B" },
            { key: "spearman", label: "Spearman" },
          ]}
          rows={stability.map((r) => ({ ...r, model: label(String(r["model"])) }))}
        />
      </section>

      <section className="panel">
        <h2>Local case explanations (selected model)</h2>
        <p className="muted">
          Positive bars push the dropout score up; negative bars push it down. Cases are
          extreme illustrative anecdotes selected by fixed criteria — not a representative
          sample and not causal effects.
        </p>
        <label className="field-inline">
          Case{" "}
          <select value={activeCase} onChange={(e) => setCaseLabel(e.target.value)}>
            {caseLabels.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        {drivers.map((r) => (
          <SignedBar
            key={String(r["feature"])}
            label={String(r["feature"])}
            value={num(r, "contribution")}
            maxAbs={maxAbs}
          />
        ))}
        {drivers.length === 0 ? (
          <p className="empty-note">No local cases available from the API yet.</p>
        ) : null}
      </section>

      <Caveat>
        SHAP explains the fitted model, not the dropout process. Correlated first-semester
        variables share credit across models, and sensitive/proxy attributes must never be
        used to justify differential treatment.
      </Caveat>
    </main>
  );
}

function PredictPage({ ready }: { ready: boolean }) {
  const [raw, setRaw] = useState<Record<string, string>>(() =>
    Object.fromEntries(FEATURES.map((f) => [f.name, String(f.defaultValue)])),
  );
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  function applyPreset(name: string) {
    const profile = { ...demoProfile(), ...(PRESETS[name] ?? {}) };
    setRaw(Object.fromEntries(Object.entries(profile).map(([k, v]) => [k, String(v)])));
    setResult(null);
    setError(null);
  }

  async function onSubmit() {
    const features: Record<string, number> = {};
    for (const f of FEATURES) {
      const text = (raw[f.name] ?? "").trim();
      const value = Number(text);
      if (text === "" || !Number.isFinite(value)) {
        setError(`Field "${f.name}" must be a number (got "${raw[f.name]}").`);
        setResult(null);
        return;
      }
      features[f.name] = value;
    }
    setBusy(true);
    setError(null);
    try {
      setResult(await predict(features));
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main>
      <section className="panel">
        <h2>Demo predictor</h2>
        <p className="muted">
          Logistic Regression (RQ3-selected) trained on the locked train split only.
          Defaults are train medians/modes; presets are illustrative edits, not real students.
          Categorical fields are UCI integer codes.
        </p>
        {!ready ? (
          <p className="empty-note">
            Predictor currently unavailable: install <code>.[dev,ml,api]</code> and place the
            UCI CSV at <code>data/raw/uci_697/data.csv</code> (or set{" "}
            <code>BASIRA_DATA_PATH</code>), then restart the API.
          </p>
        ) : null}
        <div className="preset-row">
          {Object.keys(PRESETS).map((name) => (
            <button key={name} type="button" onClick={() => applyPreset(name)}>
              {name}
            </button>
          ))}
        </div>
        <div className="form-grid">
          {FEATURES.map((f) => (
            <label key={f.name} className="field">
              <span title={f.name}>
                {f.name} {f.kind === "categorical" ? "(code)" : ""}
              </span>
              <input
                type="number"
                step="any"
                value={raw[f.name] ?? ""}
                onChange={(e) =>
                  setRaw((prev) => ({ ...prev, [f.name]: e.target.value }))
                }
              />
            </label>
          ))}
        </div>
        <button
          type="button"
          className="primary"
          disabled={busy}
          onClick={() => void onSubmit()}
        >
          {busy ? "Scoring…" : "Score profile"}
        </button>
        {error ? <p className="error-text">{error}</p> : null}
        {result ? (
          <div className="result-card">
            <div className="stat-label">
              {label(result.model)} · threshold {result.threshold}
            </div>
            <div className="stat-value">
              {(result.dropout_probability * 100).toFixed(1)}% dropout probability
            </div>
            <BarRow label="Dropout probability" value={result.dropout_probability} max={1} />
            <p>
              Predicted label at 0.5:{" "}
              <strong>{result.predicted_label === 1 ? "dropout risk" : "graduate"}</strong>.
              For a research demo only — verify the underlying records and involve a human
              advisor before any action.
            </p>
          </div>
        ) : null}
        <Caveat>
          Fairness screening (train out-of-fold) found lower dropout recall for
          scholarship holders (0.454 vs 0.847). See the Overview fairness table and
          the Phase 4 fairness report before using any score; this demo is not a
          fairness certification.
        </Caveat>
      </section>
    </main>
  );
}
