import { useRef, useState, type CSSProperties } from "react";
import type { PredictResponse, Row } from "../api";
import { predict } from "../api";
import { Caveat, Icon, Panel, Skeleton } from "../components";
import {
  FEATURES,
  FEATURE_GROUPS,
  PRESETS,
  demoProfile,
  presetProfile,
  rangeWarning,
  validateFeatureValue,
  type FeatureSpec,
} from "../features";
import { modelLabel, num, percent } from "../format";
import { usePreferences } from "../preferences";

function fieldId(feature: FeatureSpec): string {
  return `field-${feature.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
}

export function Predict({
  ready,
  unreachable = false,
  fairness,
  onRetry,
}: {
  ready: boolean | null;
  /** True when the summary request itself failed: the API cannot be
   * reached, so scorer availability is unknown (distinct from `ready`). */
  unreachable?: boolean;
  fairness: Row[];
  onRetry?: () => void;
}) {
  const { t, lang } = usePreferences();
  const [raw, setRaw] = useState<Record<string, string>>(() =>
    Object.fromEntries(FEATURES.map((feature) => [feature.name, String(feature.defaultValue)])),
  );
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [activePreset, setActivePreset] = useState<string | null>("median");
  const resultRef = useRef<HTMLDivElement | null>(null);

  const scholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "1",
  );
  const nonScholarship = fairness.find(
    (row) => row["attribute"] === "Scholarship holder" && String(row["group"]) === "0",
  );

  function update(name: string, value: string) {
    setRaw((previous) => ({ ...previous, [name]: value }));
    setActivePreset(null);
    setResult(null);
    setError(null);
  }

  function applyPreset(id: string) {
    const preset = PRESETS.find((candidate) => candidate.id === id);
    if (!preset) return;
    setRaw(
      Object.fromEntries(
        Object.entries(presetProfile(preset)).map(([name, value]) => [name, String(value)]),
      ),
    );
    setActivePreset(preset.id);
    setResult(null);
    setError(null);
  }

  function reset() {
    setRaw(
      Object.fromEntries(
        Object.entries(demoProfile()).map(([name, value]) => [name, String(value)]),
      ),
    );
    setActivePreset("median");
    setResult(null);
    setError(null);
  }

  async function onSubmit() {
    const features: Record<string, number> = {};
    for (const feature of FEATURES) {
      const text = raw[feature.name] ?? "";
      const copy = t.features[feature.name];
      const displayFeature = copy ? { ...feature, label: copy.label } : feature;
      const validationError = validateFeatureValue(displayFeature, text, lang);
      if (validationError) {
        setError(validationError);
        setResult(null);
        return;
      }
      features[feature.name] = Number(text.trim());
    }
    setBusy(true);
    setError(null);
    try {
      const response = await predict(features);
      setResult(response);
      if (window.innerWidth < 960) {
        const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        window.requestAnimationFrame(() => {
          resultRef.current?.scrollIntoView({
            behavior: reduced ? "auto" : "smooth",
            block: "nearest",
          });
        });
      }
    } catch (reason) {
      setResult(null);
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  const currentPreset = PRESETS.find((preset) => preset.id === activePreset);

  return (
    <div className="predict-layout">
      <Panel
        className="predict-form-panel"
        eyebrow={t.predict.panelEyebrow}
        title={t.predict.panelTitle}
        description={t.predict.panelDescription}
      >
        {unreachable ? (
          <div className="notice notice-warn" role="status">
            <Icon name="alert" size={20} />
            <div>
              <strong>{t.predict.unreachableTitle}</strong> {t.predict.unreachableBody}
              {onRetry ? (
                <>
                 {" "}
                  <button type="button" className="button secondary small" onClick={onRetry}>
                    {t.predict.retryConnection}
                  </button>
                </>
              ) : null}
            </div>
          </div>
        ) : ready === false ? (
          <div className="notice notice-warn" role="status">
            <Icon name="alert" size={20} />
            <div>
              <strong>{t.predict.unavailableTitle}</strong> {t.predict.unavailableBody}
            </div>
          </div>
        ) : ready === null ? (
          <div className="notice" role="status">
            <Icon name="clock" size={20} />
            <div>{t.predict.checkingAvailability}</div>
          </div>
        ) : null}

        <div className="preset-bar">
          <div className="preset-buttons" role="group" aria-label={t.predict.presetsAria}>
            {PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={activePreset === preset.id ? "preset active" : "preset"}
                aria-pressed={activePreset === preset.id}
                disabled={ready !== true}
                onClick={() => applyPreset(preset.id)}
              >
                {(t.presets[preset.id] ?? preset).label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="button ghost small"
            onClick={reset}
            disabled={ready !== true}
          >
            {t.predict.resetDefaults}
          </button>
        </div>
        <p className="preset-description">
          {currentPreset
            ? (t.presets[currentPreset.id]?.description ?? currentPreset.description)
            : t.predict.customProfile}
        </p>

        <form
          noValidate
          onSubmit={(event) => {
            event.preventDefault();
            void onSubmit();
          }}
          aria-busy={busy}
        >
          <div className="form-groups">
            {FEATURE_GROUPS.map((group) => {
              const fields = FEATURES.filter((feature) => feature.group === group.id);
              return (
                <fieldset
                  key={group.id}
                  className="form-group"
                  disabled={ready !== true || busy}
                >
                  <legend>
                    <span>{(t.groups[group.id] ?? group).title}</span>
                    <small>{(t.groups[group.id] ?? group).description}</small>
                  </legend>
                  <div className="form-grid">
                    {fields.map((feature) => {
                      const text = raw[feature.name] ?? "";
                      const copy = t.features[feature.name];
                      const displayLabel = copy?.label ?? feature.label;
                      const displayHint = copy?.hint ?? feature.hint;
                      const displayFeature = copy
                        ? { ...feature, label: displayLabel }
                        : feature;
                      const hardError = validateFeatureValue(displayFeature, text, lang);
                      const showError = hardError !== null && text.trim() !== "";
                      const warning = showError ? null : rangeWarning(displayFeature, text, lang);
                      const hintId = `${fieldId(feature)}-hint`;
                      const errorId = `${fieldId(feature)}-error`;
                      const warningId = `${fieldId(feature)}-warning`;
                      const describedBy = [
                        displayHint ? hintId : null,
                        showError ? errorId : null,
                        warning ? warningId : null,
                      ]
                        .filter(Boolean)
                        .join(" ");
                      return (
                        <label className="field" key={feature.name}>
                          <span className="field-label">
                            {displayLabel}
                            {feature.unit ? (
                              <span className="field-unit"> ({feature.unit})</span>
                            ) : null}
                            {feature.kind === "categorical" ? (
                              <span className="field-code">code</span>
                            ) : null}
                          </span>
                          {feature.options ? (
                            <select
                              id={fieldId(feature)}
                              aria-describedby={describedBy || undefined}
                              value={text}
                              onChange={(event) => update(feature.name, event.target.value)}
                            >
                              {feature.options.map((option) => (
                                <option key={option.value} value={String(option.value)}>
                                  {feature.name === "Daytime/evening attendance"
                                    ? option.value === 1
                                      ? t.options.daytime
                                      : t.options.evening
                                    : option.value === 1
                                      ? t.options.yes
                                      : t.options.no}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              id={fieldId(feature)}
                              type="number"
                              inputMode="decimal"
                              step={feature.integer ? "1" : "any"}
                              min={feature.min}
                              max={feature.max}
                              aria-describedby={describedBy || undefined}
                              aria-invalid={showError || undefined}
                              autoComplete="off"
                              value={text}
                              onChange={(event) => update(feature.name, event.target.value)}
                            />
                          )}
                          {displayHint ? (
                            <span className="field-hint" id={hintId}>
                              {displayHint}
                            </span>
                          ) : null}
                          {showError ? (
                            <span className="field-error" id={errorId}>
                              {hardError}
                            </span>
                          ) : warning ? (
                            <span className="field-warning" id={warningId}>
                              {warning}
                            </span>
                          ) : null}
                        </label>
                      );
                    })}
                  </div>
                </fieldset>
              );
            })}
          </div>

          <div className="submit-row">
            <button
              type="submit"
              className="button primary"
              disabled={ready !== true || busy}
              aria-busy={busy}
            >
              {busy ? t.predict.scoring : t.predict.scoreProfile}
            </button>
            <span className="submit-hint">{t.predict.submitHint}</span>
          </div>
          {error ? (
            <p className="form-error" role="alert">
              {error}
            </p>
          ) : null}
        </form>
      </Panel>

      <aside className="predict-aside" ref={resultRef}>
        <Panel eyebrow={t.predict.resultEyebrow} title={t.predict.resultTitle} className="result-panel">
          <div aria-live="polite" aria-atomic="true">
            {busy ? (
              <Skeleton lines={4} />
            ) : result ? (
              <ProbabilityResult result={result} />
            ) : (
              <p className="empty-note">{t.predict.emptyNote}</p>
            )}
          </div>
        </Panel>

        <div className="aside-card fairness-note">
          <div className="aside-card-head">
            <Icon name="users" size={18} />
            <h2>{t.predict.fairnessTitle}</h2>
          </div>
          <p>
            {scholarship && nonScholarship ? (
              <>
                {t.predict.fairnessBefore}{" "}
                <strong>{percent(num(scholarship, "recall_pos"))}</strong> {t.predict.fairnessVs}{" "}
                <strong>{percent(num(nonScholarship, "recall_pos"))}</strong>{" "}
                {t.predict.fairnessForNonHolders}
              </>
            ) : (
              <>{t.predict.fairnessFallback}</>
            )}{" "}
            {t.predict.fairnessClosing}
          </p>
        </div>

        <Caveat title={t.predict.caveatTitle}>{t.predict.caveatBody}</Caveat>
      </aside>
    </div>
  );
}

function ProbabilityResult({ result }: { result: PredictResponse }) {
  const { t } = usePreferences();
  const pct = result.dropout_probability * 100;
  const threshold = result.threshold * 100;
  const above = result.dropout_probability >= result.threshold;
  return (
    <div className="probability-result">
      <div className="probability-headline">
        <span className={above ? "risk-chip danger" : "risk-chip good"}>
          {above ? t.predict.riskHigher : t.predict.riskLower}
        </span>
        <span className="probability-value">{pct.toFixed(1)}%</span>
        <span className="probability-label">{t.predict.estimatedRiskLabel}</span>
      </div>
      <div
        className="probability-track"
        role="img"
        aria-label={t.predict.resultAria(pct.toFixed(1), threshold.toFixed(0))}
      >
        <div
          className={`probability-fill ${above ? "danger" : "good"}`}
          style={{ width: `${pct}%` }}
        />
        <span
          className="threshold-marker"
          style={{ "--cutoff-pos": `${threshold}%` } as CSSProperties}
        />
      </div>
      <div className="probability-scale">
        <span>0%</span>
        <span>{t.predict.demoCutoff(threshold.toFixed(0))}</span>
        <span>100%</span>
      </div>
      <div className="result-meta">
        <span className="chip chip-quiet">{modelLabel(result.model)}</span>
        <span className="chip chip-quiet">{t.predict.demoCutoff(threshold.toFixed(0))}</span>
      </div>
    </div>
  );
}
