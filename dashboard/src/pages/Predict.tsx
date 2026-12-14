import { useRef, useState, type CSSProperties } from "react";
import type { PredictResponse } from "../api";
import { localizedApiError, predict } from "../api";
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
import { modelLabel } from "../format";
import { usePreferences } from "../preferences";

function fieldId(feature: FeatureSpec): string {
  return `field-${feature.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
}

export function Predict({
  ready,
  unreachable = false,
  onRetry,
}: {
  ready: boolean | null;
  /** True when the summary request itself failed: the API cannot be
   * reached, so scorer availability is unknown (distinct from `ready`). */
  unreachable?: boolean;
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
  const [omitted, setOmitted] = useState<Record<string, boolean>>({});
  const resultRef = useRef<HTMLDivElement | null>(null);

  function toggleOmitted(name: string, checked: boolean) {
    setOmitted((previous) => ({ ...previous, [name]: checked }));
    setActivePreset(null);
    setResult(null);
    setError(null);
  }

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
    setOmitted({});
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
    setOmitted({});
    setResult(null);
    setError(null);
  }

  async function onSubmit() {
    const features: Record<string, number> = {};
    for (const feature of FEATURES) {
      if (feature.optional && omitted[feature.name]) {
        continue; // omitted optional: backend fills its locked-train baseline
      }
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
      setError(localizedApiError(reason, t.apiErrors));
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
              const groupCopy = t.groups[group.id] ?? group;
              const collapsible = group.id === "family" || group.id === "context";
              const grid = (
                  <div className="form-grid">
                    {fields.map((feature) => {
                      const text = raw[feature.name] ?? "";
                      const copy = t.features[feature.name];
                      const displayLabel = copy?.label ?? feature.label;
                      const displayHint = copy?.hint ?? feature.hint;
                      const displayFeature = copy
                        ? { ...feature, label: displayLabel }
                        : feature;
                      const isOmitted = Boolean(feature.optional && omitted[feature.name]);
                      const hardError = isOmitted
                        ? null
                        : validateFeatureValue(displayFeature, text, lang);
                      const showError = hardError !== null && text.trim() !== "";
                      const warning = showError || isOmitted ? null : rangeWarning(displayFeature, text, lang);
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
                        <div className="field" key={feature.name}>
                          <label className="field-label" htmlFor={fieldId(feature)}>
                            {displayLabel}
                            {feature.unit ? (
                              <span className="field-unit"> ({feature.unit})</span>
                            ) : null}
                            {feature.kind === "categorical" && !feature.options ? (
                              <span className="field-code">{lang === "ar" ? "رمز" : "code"}</span>
                            ) : null}
                          </label>
                          {feature.options ? (
                            <select
                              id={fieldId(feature)}
                              aria-describedby={describedBy || undefined}
                              aria-invalid={showError || undefined}
                              disabled={isOmitted || ready !== true || busy}
                              value={text}
                              onChange={(event) => update(feature.name, event.target.value)}
                            >
                              {feature.options.map((option) => (
                                <option key={option.value} value={String(option.value)}>
                                  {lang === "ar" ? option.ar : option.en}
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
                              disabled={isOmitted || ready !== true || busy}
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
                          {feature.optional ? (
                            <label className="field-omit">
                              <input
                                type="checkbox"
                                checked={isOmitted}
                                disabled={ready !== true || busy}
                                onChange={(event) =>
                                  toggleOmitted(feature.name, event.target.checked)
                                }
                              />
                              <span>{t.predict.notProvided}</span>
                            </label>
                          ) : null}
                        </div>
                      );
                    })}
                  </div>
              );
              return collapsible ? (
                <details key={group.id} className="form-group collapsible-group">
                  <summary className="group-summary">
                    <span>{groupCopy.title}</span>
                    <small>{groupCopy.description}</small>
                  </summary>
                  {grid}
                </details>
              ) : (
                <fieldset
                  key={group.id}
                  className="form-group"
                  disabled={ready !== true || busy}
                >
                  <legend>
                    <span>{groupCopy.title}</span>
                    <small>{groupCopy.description}</small>
                  </legend>
                  {grid}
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
          {result && result.imputed_count ? (
            <p className="result-imputed-notice" role="status">
              {t.predict.imputedNotice(result.imputed_count)}
            </p>
          ) : null}
          {result && result.near_threshold ? (
            <p className="result-imputed-notice" role="status">
              {t.predict.nearThresholdNotice}
            </p>
          ) : null}
          {result && result.unsupported_features && result.unsupported_features.length > 0 ? (
            <p className="result-imputed-notice" role="status">
              {t.predict.unsupportedNotice(result.unsupported_features.length)}
            </p>
          ) : null}
          {result ? (
            <p className="result-advisory">{t.predict.probabilityPolicyNote}</p>
          ) : null}
          <p className="result-advisory">{t.predict.resultAdvisory}</p>
        </Panel>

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
