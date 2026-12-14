import { useRef, useState } from "react";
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
import { fmt, modelLabel, num, percent } from "../format";

function fieldId(feature: FeatureSpec): string {
  return `field-${feature.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
}

export function Predict({
  ready,
  fairness,
}: {
  ready: boolean | null;
  fairness: Row[];
}) {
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
      const validationError = validateFeatureValue(feature, text);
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
        eyebrow="Profile inputs"
        title="Describe one student"
        description="Defaults are locked-train medians and modes. Presets are illustrative edits, not real students. Editing any field clears the previous score. Check each field's scale hint before scoring — grades are entered on their own scales, not as percentages."
      >
        {ready === false ? (
          <div className="notice notice-warn" role="status">
            <Icon name="alert" size={20} />
            <div>
              <strong>Predictor unavailable.</strong> The API is running, but the local UCI CSV or
              the <code>ml</code> extra is missing. Install{" "}
              <code>.[dev,ml,api]</code>, place the CSV at{" "}
              <code>data/raw/uci_697/data.csv</code>, then restart <code>make api</code>.
              Read-only tabs still work.
            </div>
          </div>
        ) : ready === null ? (
          <div className="notice" role="status">
            <Icon name="clock" size={20} />
            <div>Checking predictor availability…</div>
          </div>
        ) : null}

        <div className="preset-bar">
          <div className="preset-buttons" role="group" aria-label="Profile presets">
            {PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={activePreset === preset.id ? "preset active" : "preset"}
                aria-pressed={activePreset === preset.id}
                disabled={ready !== true}
                onClick={() => applyPreset(preset.id)}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="button ghost small"
            onClick={reset}
            disabled={ready !== true}
          >
            Reset to defaults
          </button>
        </div>
        <p className="preset-description">
          {currentPreset
            ? currentPreset.description
            : "Custom profile — edits are no longer the preset."}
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
                    <span>{group.title}</span>
                    <small>{group.description}</small>
                  </legend>
                  <div className="form-grid">
                    {fields.map((feature) => {
                      const text = raw[feature.name] ?? "";
                      const hardError = validateFeatureValue(feature, text);
                      const showError = hardError !== null && text.trim() !== "";
                      const warning = showError ? null : rangeWarning(feature, text);
                      const hintId = `${fieldId(feature)}-hint`;
                      const errorId = `${fieldId(feature)}-error`;
                      const warningId = `${fieldId(feature)}-warning`;
                      const describedBy = [
                        feature.hint ? hintId : null,
                        showError ? errorId : null,
                        warning ? warningId : null,
                      ]
                        .filter(Boolean)
                        .join(" ");
                      return (
                        <label className="field" key={feature.name}>
                          <span className="field-label">
                            {feature.label}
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
                                  {option.label}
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
                          {feature.hint ? (
                            <span className="field-hint" id={hintId}>
                              {feature.hint}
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
              {busy ? "Scoring…" : "Score profile"}
            </button>
            <span className="submit-hint">
              Scores one profile from the completed-semester record you entered. Nothing is
              stored.
            </span>
          </div>
          {error ? (
            <p className="form-error" role="alert">
              {error}
            </p>
          ) : null}
        </form>
      </Panel>

      <aside className="predict-aside" ref={resultRef}>
        <Panel eyebrow="Result" title="Dropout score" className="result-panel">
          <div aria-live="polite" aria-atomic="true">
            {busy ? (
              <Skeleton lines={4} />
            ) : result ? (
              <ProbabilityResult result={result} />
            ) : (
              <p className="empty-note">
                Choose a preset or edit the profile, then score it to see the probability.
              </p>
            )}
          </div>
        </Panel>

        <div className="aside-card fairness-note">
          <div className="aside-card-head">
            <Icon name="users" size={18} />
            <h2>Fairness disclosure</h2>
          </div>
          <p>
            {scholarship && nonScholarship ? (
              <>
                Train out-of-fold screening found lower dropout recall for scholarship holders:{" "}
                <strong>{percent(num(scholarship, "recall_pos"))}</strong> vs{" "}
                <strong>{percent(num(nonScholarship, "recall_pos"))}</strong> for non-holders.
              </>
            ) : (
              <>
                The committed fairness screen flags a scholarship-holder recall gap on train
                out-of-fold predictions.
              </>
            )}{" "}
            Read the Overview fairness table before using any score. This demo is not a fairness
            certification.
          </p>
        </div>

        <Caveat title="A score is not a decision.">
          The probability is an associational model output. Verify the underlying records and
          involve a human advisor before any action. Do not use this demo to rank or sanction
          students.
        </Caveat>
      </aside>
    </div>
  );
}

function ProbabilityResult({ result }: { result: PredictResponse }) {
  const pct = result.dropout_probability * 100;
  const threshold = result.threshold * 100;
  const above = result.dropout_probability >= result.threshold;
  return (
    <div className="probability-result">
      <div className="probability-headline">
        <span className={above ? "risk-chip danger" : "risk-chip good"}>
          {above ? "At/above threshold · dropout risk" : "Below threshold · graduate"}
        </span>
        <span className="probability-value">{pct.toFixed(1)}%</span>
        <span className="probability-label">dropout probability</span>
      </div>
      <div
        className="probability-track"
        role="img"
        aria-label={`Dropout probability ${pct.toFixed(1)} percent, threshold ${threshold} percent`}
      >
        <div
          className={`probability-fill ${above ? "danger" : "good"}`}
          style={{ width: `${pct}%` }}
        />
        <span className="threshold-marker" style={{ left: `${threshold}%` }} />
      </div>
      <div className="probability-scale">
        <span>0%</span>
        <span>threshold {threshold.toFixed(0)}%</span>
        <span>100%</span>
      </div>
      <div className="result-meta">
        <span className="chip chip-quiet">{modelLabel(result.model)}</span>
        <span className="chip chip-quiet">threshold {result.threshold.toFixed(2)}</span>
        <span className="chip chip-quiet">p = {fmt(result.dropout_probability)}</span>
      </div>
    </div>
  );
}
