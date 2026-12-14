import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ErrorBox, Icon, StatusPill, type IconName, type Tone } from "./components";
import { useDashboardData } from "./data";
import { Explanations } from "./pages/Explanations";
import { Overview } from "./pages/Overview";
import { Performance } from "./pages/Performance";
import { Predict } from "./pages/Predict";

const TABS = [
  {
    id: "overview",
    label: "Overview",
    icon: "grid",
    title: "Study overview",
    description:
      "Dropout early warning at the end of the first semester, with the cost-aware model choice and subgroup screening in one place.",
  },
  {
    id: "performance",
    label: "Performance",
    icon: "gauge",
    title: "Performance & cost",
    description:
      "Locked-split metrics, the cost-aware selection rule, and the RQ1/RQ2 experiments.",
  },
  {
    id: "explanations",
    label: "Explanations",
    icon: "target",
    title: "Explanations",
    description:
      "Global SHAP importance, refit stability, and signed drivers for illustrative cases.",
  },
  {
    id: "predict",
    label: "Predict",
    icon: "pulse",
    title: "Score a demo profile",
    description:
      "Enter one student's details manually to see the model's estimated dropout risk. Nothing is stored.",
  },
] as const satisfies ReadonlyArray<{
  id: string;
  label: string;
  icon: IconName;
  title: string;
  description: string;
}>;

type Tab = (typeof TABS)[number]["id"];

function tabFromHash(): Tab {
  const hash = window.location.hash.replace(/^#\/?/, "");
  return TABS.some((entry) => entry.id === hash) ? (hash as Tab) : "overview";
}

export default function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash);
  const { data, errors, loading, reload } = useDashboardData();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const active = TABS.find((entry) => entry.id === tab) ?? TABS[0];

  useEffect(() => {
    const onHashChange = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  function selectTab(id: Tab) {
    setTab(id);
    const nextHash = `#${id}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, "", nextHash);
    }
  }

  function onTabKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let nextIndex = index;
    if (event.key === "ArrowRight") nextIndex = (index + 1) % TABS.length;
    else if (event.key === "ArrowLeft") nextIndex = (index - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = TABS.length - 1;
    else return;
    event.preventDefault();
    const next = TABS[nextIndex];
    selectTab(next.id);
    tabRefs.current[nextIndex]?.focus();
  }

  const failedCount = Object.keys(errors).length;
  const offline = failedCount >= 5;
  const status: { label: string; tone: Tone } = loading
    ? { label: "Connecting…", tone: "neutral" }
    : offline
      ? { label: "API unreachable", tone: "bad" }
      : failedCount > 0
        ? { label: `${failedCount} endpoint${failedCount === 1 ? "" : "s"} unavailable`, tone: "warn" }
        : { label: "API connected", tone: "ok" };

  const readiness = data.summary
    ? data.summary.prediction_ready
    : errors.summary
      ? false
      : null;
  // The summary request itself failed: we cannot know whether the scorer is
  // available, so Predict must say "unreachable" — not "scorer unavailable".
  const summaryUnreachable = !loading && !data.summary && Boolean(errors.summary);

  const overviewError = errors.summary ?? errors.fairness ?? errors.frontier;
  const performanceError =
    errors.models ?? errors.costs ?? errors.frontier ?? errors.outliers ?? errors.transfer;
  const explanationsError = errors.importance ?? errors.stability ?? errors.cases;

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <header className="topbar">
        <div className="shell topbar-inner">
          <a
            className="brand"
            href="#overview"
            onClick={(event) => {
              event.preventDefault();
              selectTab("overview");
            }}
          >
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 32 32" width="32" height="32" role="presentation">
                <rect width="32" height="32" rx="9" fill="currentColor" opacity="0.12" />
                <path d="M9 22V10" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
                <path d="M9 10h6.5a3.5 3.5 0 0 1 0 7H9" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                <circle cx="22.5" cy="21" r="2.2" fill="currentColor" />
              </svg>
            </span>
            <span className="brand-text">
              <strong>Basira</strong>
              <small>Student analytics</small>
            </span>
          </a>
          <div className="topbar-actions">
            <StatusPill tone={status.tone}>{status.label}</StatusPill>
            {failedCount > 0 && !loading ? (
              <button
                type="button"
                className="button ghost small"
                onClick={() => void reload()}
              >
                Retry
              </button>
            ) : null}
            <span className="prototype-badge">Research prototype</span>
          </div>
        </div>
      </header>

      <div className="shell page-shell">
        <section className="page-head" aria-labelledby="page-title">
          <p className="eyebrow">Phase 4 · early warning from the completed-semester record</p>
          <h1 id="page-title">{active.title}</h1>
          <p className="page-sub">{active.description}</p>
          <div className="meta-chips">
            <span>UCI #697</span>
            <span>n = 3,630</span>
            <span>30 profile fields</span>
            <span>test data held back</span>
          </div>
        </section>

        <nav className="tabs" role="tablist" aria-label="Dashboard sections">
          {TABS.map((entry, index) => {
            const selected = tab === entry.id;
            return (
              <button
                key={entry.id}
                ref={(element) => {
                  tabRefs.current[index] = element;
                }}
                id={`tab-${entry.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`panel-${entry.id}`}
                tabIndex={selected ? 0 : -1}
                className={selected ? "tab active" : "tab"}
                onClick={() => selectTab(entry.id)}
                onKeyDown={(event) => onTabKeyDown(event, index)}
              >
                <Icon name={entry.icon} size={16} />
                {entry.label}
              </button>
            );
          })}
        </nav>

        {offline ? (
          <ErrorBox
            title="Cannot reach the API"
            message={errors.summary ?? "All report endpoints failed."}
            onRetry={reload}
          />
        ) : null}

        <main id="main" tabIndex={-1} className="main-content">
          <div
            id="panel-overview"
            role="tabpanel"
            aria-labelledby="tab-overview"
            hidden={tab !== "overview"}
            tabIndex={0}
            className="tab-panel"
          >
            <Overview
              summary={data.summary}
              fairness={data.fairness}
              frontier={data.frontier}
              loading={loading}
              error={overviewError}
              onRetry={reload}
            />
          </div>
          <div
            id="panel-performance"
            role="tabpanel"
            aria-labelledby="tab-performance"
            hidden={tab !== "performance"}
            tabIndex={0}
            className="tab-panel"
          >
            <Performance
              models={data.models}
              costs={data.costs}
              frontier={data.frontier}
              outliers={data.outliers}
              transfer={data.transfer}
              loading={loading}
              error={performanceError}
              onRetry={reload}
            />
          </div>
          <div
            id="panel-explanations"
            role="tabpanel"
            aria-labelledby="tab-explanations"
            hidden={tab !== "explanations"}
            tabIndex={0}
            className="tab-panel"
          >
            <Explanations
              importance={data.importance}
              stability={data.stability}
              cases={data.cases}
              loading={loading}
              error={explanationsError}
              onRetry={reload}
            />
          </div>
          <div
            id="panel-predict"
            role="tabpanel"
            aria-labelledby="tab-predict"
            hidden={tab !== "predict"}
            tabIndex={0}
            className="tab-panel"
          >
            <Predict
              ready={readiness}
              unreachable={summaryUnreachable}
              fairness={data.fairness}
              onRetry={() => void reload()}
            />
          </div>
        </main>

        <footer className="footer">
          <p>
            <strong>Basira</strong> · production-oriented research prototype · scores are
            associational, not causal, and not automated decisions.
          </p>
          <p>
            Data: saved Phase 2–4 report tables · scores use the completed-semester record
            entered in Predict · see the project reports for the underlying evidence.
          </p>
        </footer>
      </div>
    </>
  );
}
