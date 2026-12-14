import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ErrorBox, Icon, StatusPill, type IconName } from "./components";
import { deriveConnectionStatus } from "./connection";
import { useDashboardData } from "./data";
import { Explanations } from "./pages/Explanations";
import { Overview } from "./pages/Overview";
import { Performance } from "./pages/Performance";
import { Predict } from "./pages/Predict";
import { usePreferences } from "./preferences";

const TABS = [
  { id: "overview", icon: "grid" },
  { id: "performance", icon: "gauge" },
  { id: "explanations", icon: "target" },
  { id: "predict", icon: "pulse" },
] as const satisfies ReadonlyArray<{
  id: string;
  icon: IconName;
}>;

type Tab = (typeof TABS)[number]["id"];

function tabFromHash(): Tab {
  const hash = window.location.hash.replace(/^#\/?/, "");
  return TABS.some((entry) => entry.id === hash) ? (hash as Tab) : "overview";
}

export default function App() {
  const { t, lang, dir, theme, toggleLanguage, toggleTheme } = usePreferences();
  const [tab, setTab] = useState<Tab>(tabFromHash);
  const { data, errors, loading, reload } = useDashboardData();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const active = TABS.find((entry) => entry.id === tab) ?? TABS[0];
  const activeCopy = t.tabs[active.id] ?? t.tabs.overview;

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
    // In RTL the visual tab order is reversed, so arrow keys follow it.
    const step = dir === "rtl" ? -1 : 1;
    let nextIndex = index;
    if (event.key === "ArrowRight") nextIndex = (index + step + TABS.length) % TABS.length;
    else if (event.key === "ArrowLeft") nextIndex = (index - step + TABS.length) % TABS.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = TABS.length - 1;
    else return;
    event.preventDefault();
    const next = TABS[nextIndex];
    selectTab(next.id);
    tabRefs.current[nextIndex]?.focus();
  }

  // Connection/readiness derivation lives in ./connection (see its header
  // comment for the exact pipeline position). App only renders the result:
  // pill + retry in the top bar, offline banner, and Predict props below.
  const connection = deriveConnectionStatus({
    loading,
    failedCount: Object.keys(errors).length,
    hasSummary: Boolean(data.summary),
    summaryError: errors.summary,
    summaryReady: data.summary ? data.summary.prediction_ready : null,
  });

  const overviewError = errors.summary ?? errors.fairness ?? errors.frontier;
  const performanceError =
    errors.models ?? errors.costs ?? errors.frontier ?? errors.outliers ?? errors.transfer;
  const explanationsError = errors.importance ?? errors.stability ?? errors.cases;

  const pillLabel =
    connection.kind === "checking"
      ? t.connectionChecking
      : connection.kind === "connected"
        ? t.connectionConnected
        : connection.kind === "unreachable"
          ? t.connectionUnreachable
          : t.connectionPartial(connection.failedCount);

  return (
    <div className="dash-root" dir={dir} lang={lang} data-theme={theme}>
      <a className="skip-link" href="#main">
        {t.skipToContent}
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
              <small>{t.brandSub}</small>
            </span>
          </a>
          <div className="topbar-actions">
            <StatusPill tone={connection.pillTone}>{pillLabel}</StatusPill>
            {connection.showRetry ? (
              <button
                type="button"
                className="button ghost small"
                onClick={() => void reload()}
              >
                {t.retry}
              </button>
            ) : null}
            <button
              type="button"
              className="button ghost small topbar-pref-btn"
              onClick={toggleLanguage}
              aria-label={t.languageToggleAria}
            >
              {lang === "en" ? "العربية" : "English"}
            </button>
            <button
              type="button"
              className="button ghost small topbar-pref-btn"
              onClick={toggleTheme}
              aria-pressed={theme === "dark"}
            >
              {theme === "dark" ? t.themeToLight : t.themeToDark}
            </button>
            <span className="prototype-badge">{t.prototypeBadge}</span>
          </div>
        </div>
      </header>

      <div className="shell page-shell">
        <section className="page-head" aria-labelledby="page-title">
          <p className="eyebrow">{t.pageEyebrow}</p>
          <h1 id="page-title">{activeCopy.title}</h1>
          <p className="page-sub">{activeCopy.description}</p>
          <div className="meta-chips">
            <span>UCI #697</span>
            <span>n = 3,630</span>
            <span>{t.chips.fields}</span>
            <span>{t.chips.testHeldBack}</span>
          </div>
        </section>

        <nav className="tabs" role="tablist" aria-label={t.tabsAria}>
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
                {(t.tabs[entry.id] ?? t.tabs.overview).label}
              </button>
            );
          })}
        </nav>

        {connection.kind === "unreachable" ? (
          <ErrorBox
            title={t.offlineTitle}
            message={errors.summary ?? t.connectionUnreachable}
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
              ready={
                connection.predictor === "ready"
                  ? true
                  : connection.predictor === "checking"
                    ? null
                    : false
              }
              unreachable={connection.unreachable}
              fairness={data.fairness}
              onRetry={() => void reload()}
            />
          </div>
        </main>

        <footer className="footer">
          <p>
            <strong>Basira</strong> · {t.footerLine1}
          </p>
          <p>{t.footerLine2}</p>
        </footer>
      </div>
    </div>
  );
}
