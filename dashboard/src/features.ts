import type { CodeOption } from "./codebook";
import { UCI_CODE_OPTIONS } from "./codebook";
import type { Lang } from "./i18n";

export type FeatureKind = "numeric" | "categorical" | "binary";

export type GroupId =
  | "background"
  | "application"
  | "family"
  | "finance"
  | "semester"
  | "context";

export type FeatureOption = CodeOption;

export interface FeatureSpec {
  /** Exact UCI #697 column name expected by the API. Never rename: the
   * backend validates this exact key set (including the dataset's own
   * semester column names); user-facing wording lives in `label`/`hint`. */
  name: string;
  label: string;
  kind: FeatureKind;
  defaultValue: number;
  group: GroupId;
  hint?: string;
  unit?: string;
  options?: FeatureOption[];
  /** Hard scale bound enforced on submit (e.g. grades on a 0-20 scale). */
  min?: number;
  max?: number;
  /** Whole-number fields only (counts and codes). */
  integer?: boolean;
  /** Min/max observed in the UCI #697 dataset; outside values warn (the
   * score would extrapolate) but are not blocked. Informational only. */
  observedMin?: number;
  observedMax?: number;
  /** Secondary/contextual field the user may omit; the API fills it with
   * the locked-train baseline and reports it as imputed. Mirrors the
   * backend `OPTIONAL_FEATURES` list. */
  optional?: boolean;
}

export interface FeatureGroup {
  id: GroupId;
  title: string;
  description: string;
}

const YES_NO: FeatureOption[] = UCI_CODE_OPTIONS["International"];
const ATTENDANCE: FeatureOption[] = UCI_CODE_OPTIONS["Daytime/evening attendance"];

export const FEATURE_GROUPS: FeatureGroup[] = [
  {
    id: "background",
    title: "Student background",
    description: "Who the student is at enrolment. Codes are shown as stored in UCI #697.",
  },
  {
    id: "application",
    title: "Application & prior study",
    description: "How the student applied and their prior qualification.",
  },
  {
    id: "family",
    title: "Family education",
    description: "Parents' qualification and occupation codes.",
  },
  {
    id: "finance",
    title: "Fees & funding",
    description: "Scholarship, debtor status, and whether tuition fees are up to date.",
  },
  {
    id: "semester",
    title: "Latest semester performance",
    description:
      "Curricular units for the completed semester you are entering. Use that semester's counts and its average grade.",
  },
  {
    id: "context",
    title: "Macroeconomic context",
    description: "Cohort-level indicators; they do not describe an individual student.",
  },
];

/**
 * The 30 prediction-point UCI #697 features, grouped for the demo form.
 * Labels use general completed-semester wording for manual entry; the
 * `name` keys keep the dataset's exact column names the API requires.
 * Defaults are locked-train medians (numeric) / modes (categorical codes).
 * Binary meanings are the documented UCI 0/1 flags; Gender follows the
 * UCI codebook (1 = male, 0 = female, verified Part 4). Categorical code
 * fields are dropdowns whose labels come from `codebook.ts`.
 * `observedMin/observedMax` are the full-dataset (4,424 rows) observed
 * ranges, verified against the local UCI CSV; they drive warnings only.
 */
export const FEATURES: FeatureSpec[] = [
  {
    name: "Marital status",
    label: "Marital status",
    kind: "categorical",
    defaultValue: 1,
    group: "background",
    hint: "UCI code, whole number 1–6",
    options: UCI_CODE_OPTIONS["Marital status"],
    min: 1,
    max: 6,
    integer: true,
  },
  {
    name: "Gender",
    label: "Gender",
    kind: "categorical",
    defaultValue: 0,
    group: "background",
    hint: "UCI codebook: 1 = male, 0 = female",
    options: UCI_CODE_OPTIONS["Gender"],
    min: 0,
    max: 1,
    integer: true,
  },
  {
    name: "Age at enrollment",
    label: "Age at enrollment",
    kind: "numeric",
    defaultValue: 20,
    group: "background",
    hint: "Whole years · dataset ages: 17–70",
    unit: "years",
    min: 0,
    max: 120,
    integer: true,
    observedMin: 17,
    observedMax: 70,
  },
  {
    name: "Nacionality",
    label: "Nationality",
    kind: "categorical",
    defaultValue: 1,
    group: "background",
    hint: "UCI nationality code — choose from the list",
    options: UCI_CODE_OPTIONS["Nacionality"],
    min: 1,
    integer: true,
  },
  {
    name: "International",
    label: "International student",
    kind: "binary",
    defaultValue: 0,
    group: "background",
    options: YES_NO,
  },
  {
    name: "Displaced",
    label: "Displaced",
    kind: "binary",
    defaultValue: 1,
    group: "background",
    options: YES_NO,
  },
  {
    name: "Educational special needs",
    label: "Educational special needs",
    kind: "binary",
    defaultValue: 0,
    group: "background",
    options: YES_NO,
  },
  {
    name: "Application mode",
    label: "Application mode",
    kind: "categorical",
    defaultValue: 1,
    group: "application",
    hint: "UCI application-mode code — choose from the list",
    options: UCI_CODE_OPTIONS["Application mode"],
    min: 1,
    integer: true,
  },
  {
    name: "Application order",
    label: "Application order",
    kind: "categorical",
    defaultValue: 1,
    group: "application",
    hint: "Preference order: 0 = first choice … 9 = last choice (UCI codebook)",
    options: UCI_CODE_OPTIONS["Application order"],
    min: 0,
    max: 9,
    integer: true,
  },
  {
    name: "Course",
    label: "Course",
    kind: "categorical",
    defaultValue: 9500,
    group: "application",
    hint: "UCI course/program code — choose from the list",
    options: UCI_CODE_OPTIONS["Course"],
    min: 1,
    integer: true,
  },
  {
    name: "Daytime/evening attendance",
    label: "Attendance",
    kind: "binary",
    defaultValue: 1,
    group: "application",
    options: ATTENDANCE,
  },
  {
    name: "Previous qualification",
    label: "Previous qualification",
    kind: "categorical",
    defaultValue: 1,
    group: "application",
    hint: "UCI previous-qualification code — choose from the list",
    options: UCI_CODE_OPTIONS["Previous qualification"],
    min: 1,
    integer: true,
  },
  {
    name: "Previous qualification (grade)",
    label: "Previous qualification grade",
    kind: "numeric",
    defaultValue: 133.1,
    group: "application",
    hint: "0–200 scale (not 0–100): a 70% result is entered as 140 · dataset range: 95–190",
    min: 0,
    max: 200,
    observedMin: 95,
    observedMax: 190,
  },
  {
    name: "Admission grade",
    label: "Admission grade",
    kind: "numeric",
    defaultValue: 126.5,
    group: "application",
    hint: "0–200 scale (not 0–100): a 63% result is entered as 126 · dataset range: 95–190",
    min: 0,
    max: 200,
    observedMin: 95,
    observedMax: 190,
  },
  {
    name: "Mother's qualification",
    label: "Mother's qualification",
    kind: "categorical",
    defaultValue: 37,
    group: "family",
    hint: "UCI qualification code — choose from the list, or leave not provided",
    options: UCI_CODE_OPTIONS["Mother's qualification"],
    min: 1,
    integer: true,
    optional: true,
  },
  {
    name: "Father's qualification",
    label: "Father's qualification",
    kind: "categorical",
    defaultValue: 37,
    group: "family",
    hint: "UCI qualification code — choose from the list, or leave not provided",
    options: UCI_CODE_OPTIONS["Father's qualification"],
    min: 1,
    integer: true,
    optional: true,
  },
  {
    name: "Mother's occupation",
    label: "Mother's occupation",
    kind: "categorical",
    defaultValue: 9,
    group: "family",
    hint: "UCI occupation code — choose from the list, or leave not provided",
    options: UCI_CODE_OPTIONS["Mother's occupation"],
    min: 0,
    integer: true,
    optional: true,
  },
  {
    name: "Father's occupation",
    label: "Father's occupation",
    kind: "categorical",
    defaultValue: 9,
    group: "family",
    hint: "UCI occupation code — choose from the list, or leave not provided",
    options: UCI_CODE_OPTIONS["Father's occupation"],
    min: 0,
    integer: true,
    optional: true,
  },
  {
    name: "Scholarship holder",
    label: "Scholarship holder",
    kind: "binary",
    defaultValue: 0,
    group: "finance",
    options: YES_NO,
  },
  {
    name: "Debtor",
    label: "Debtor",
    kind: "binary",
    defaultValue: 0,
    group: "finance",
    options: YES_NO,
  },
  {
    name: "Tuition fees up to date",
    label: "Tuition fees up to date",
    kind: "binary",
    defaultValue: 1,
    group: "finance",
    options: YES_NO,
  },
  {
    name: "Curricular units 1st sem (credited)",
    label: "Credited units",
    kind: "numeric",
    defaultValue: 0,
    group: "semester",
    hint: "Whole-number count for the semester you enter · dataset range: 0–20",
    min: 0,
    integer: true,
    observedMin: 0,
    observedMax: 20,
  },
  {
    name: "Curricular units 1st sem (enrolled)",
    label: "Enrolled units",
    kind: "numeric",
    defaultValue: 6,
    group: "semester",
    hint: "Whole-number count for the semester you enter · dataset range: 0–26",
    min: 0,
    integer: true,
    observedMin: 0,
    observedMax: 26,
  },
  {
    name: "Curricular units 1st sem (evaluations)",
    label: "Evaluations",
    kind: "numeric",
    defaultValue: 8,
    group: "semester",
    hint: "Whole-number count for the semester you enter · dataset range: 0–45",
    min: 0,
    integer: true,
    observedMin: 0,
    observedMax: 45,
  },
  {
    name: "Curricular units 1st sem (approved)",
    label: "Approved units",
    kind: "numeric",
    defaultValue: 5,
    group: "semester",
    hint: "Whole-number count for the semester you enter · dataset range: 0–26",
    min: 0,
    integer: true,
    observedMin: 0,
    observedMax: 26,
  },
  {
    name: "Curricular units 1st sem (grade)",
    label: "Average grade",
    kind: "numeric",
    defaultValue: 12.4,
    group: "semester",
    hint: "0–20 scale (not 0–100): a 65% average is entered as 13 · enter 0 if no grade was recorded",
    min: 0,
    max: 20,
  },
  {
    name: "Curricular units 1st sem (without evaluations)",
    label: "Units without evaluations",
    kind: "numeric",
    defaultValue: 0,
    group: "semester",
    hint: "Whole-number count for the semester you enter · dataset range: 0–12",
    min: 0,
    integer: true,
    observedMin: 0,
    observedMax: 12,
  },
  {
    name: "Unemployment rate",
    label: "Unemployment rate",
    kind: "numeric",
    defaultValue: 11.1,
    group: "context",
    hint: "Percent (0–100) · dataset range: 7.6–16.2",
    unit: "%",
    min: 0,
    max: 100,
    observedMin: 7.6,
    observedMax: 16.2,
    optional: true,
  },
  {
    name: "Inflation rate",
    label: "Inflation rate",
    kind: "numeric",
    defaultValue: 1.4,
    group: "context",
    hint: "Percent per year (can be negative) · dataset range: −0.8–3.7",
    unit: "%",
    observedMin: -0.8,
    observedMax: 3.7,
    optional: true,
  },
  {
    name: "GDP",
    label: "GDP growth",
    kind: "numeric",
    defaultValue: 0.32,
    group: "context",
    hint: "Percent per year (can be negative) · dataset range: −4.06–3.51",
    unit: "%",
    observedMin: -4.06,
    observedMax: 3.51,
    optional: true,
  },
];

/**
 * Hard validation for one manual entry: returns an error message, or null
 * when the value is acceptable. Enforces the documented grade scales
 * (0-20 semester grade, 0-200 previous/admission grades), non-negative
 * whole-number counts/codes, and each field's `min`/`max` bounds. The
 * backend performs no range checks, so this is the only guard against
 * silently extrapolating an out-of-scale value (e.g. 100 on a 0-20 grade).
 */
export function validateFeatureValue(
  feature: FeatureSpec,
  rawText: string,
  lang: Lang = "en",
): string | null {
  const ar = lang === "ar";
  const text = rawText.trim();
  if (text === "") {
    return ar
      ? `حقل «${feature.label}» مطلوب — أدخل رقمًا.`
      : `“${feature.label}” is required — enter a number.`;
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    return ar
      ? `يجب أن يكون «${feature.label}» رقمًا (أدخلت «${rawText}»).`
      : `“${feature.label}” must be a number (got “${rawText}”).`;
  }
  if (feature.integer && !Number.isInteger(value)) {
    return ar
      ? `يجب أن يكون «${feature.label}» عددًا صحيحًا (أدخلت ${value}).`
      : `“${feature.label}” must be a whole number (got ${value}).`;
  }
  if (feature.max === 20 && value > 20) {
    return ar
      ? `يستخدم «${feature.label}» مقياسًا من 0 إلى 20، لذا ${value} خارج النطاق. ` +
          "إذا كان الرقم نسبة مئوية (0–100)، حوّله أولًا: النسبة ÷ 5 = الدرجة /20."
      : `“${feature.label}” uses a 0–20 scale, so ${value} is out of range. ` +
          "If your value is a percentage (0–100), convert it first: percentage ÷ 5 = grade /20.";
  }
  if (feature.max === 200 && value > 200) {
    return ar
      ? `يستخدم «${feature.label}» مقياسًا من 0 إلى 200، لذا ${value} خارج النطاق. ` +
          "إذا كان الرقم نسبة مئوية (0–100)، حوّله أولًا: النسبة × 2 = الدرجة /200."
      : `“${feature.label}” uses a 0–200 scale, so ${value} is out of range. ` +
          "If your value is a percentage (0–100), convert it first: percentage × 2 = grade /200.";
  }
  if (feature.min !== undefined && value < feature.min) {
    return ar
      ? `يجب ألا يقل «${feature.label}» عن ${feature.min} (أدخلت ${value}).`
      : `“${feature.label}” must be at least ${feature.min} (got ${value}).`;
  }
  if (feature.max !== undefined && value > feature.max) {
    return ar
      ? `يجب ألا يزيد «${feature.label}» عن ${feature.max} (أدخلت ${value}).`
      : `“${feature.label}” must be at most ${feature.max} (got ${value}).`;
  }
  return null;
}

/**
 * Soft warning for values inside the hard bounds but outside the range
 * observed in the dataset: the score would extrapolate beyond the data
 * the model was trained on. Returns null when there is nothing to warn.
 */
export function rangeWarning(
  feature: FeatureSpec,
  rawText: string,
  lang: Lang = "en",
): string | null {
  if (feature.observedMin === undefined && feature.observedMax === undefined) {
    return null;
  }
  const value = Number(rawText.trim());
  if (rawText.trim() === "" || !Number.isFinite(value)) {
    return null;
  }
  const below = feature.observedMin !== undefined && value < feature.observedMin;
  const above = feature.observedMax !== undefined && value > feature.observedMax;
  if (!below && !above) {
    return null;
  }
  const lo = feature.observedMin ?? "…";
  const hi = feature.observedMax ?? "…";
  if (feature.max === 200 && below) {
    return lang === "ar"
      ? `أقل من نطاق البيانات (${lo}–${hi}). هل أدخلت نسبة مئوية من 0 إلى 100؟ ` +
          "هذا الحقل يستخدم مقياس 0–200 (النسبة × 2)."
      : `Below the dataset range (${lo}–${hi}). Is this a 0–100 percentage? ` +
          "This field uses the 0–200 scale (percentage × 2).";
  }
  return lang === "ar"
    ? `خارج النطاق المشاهد في البيانات (${lo}–${hi})؛ قد يقدّر النموذج خارج نطاق بياناته.`
    : `Outside the range seen in the dataset (${lo}–${hi}); the score may extrapolate.`;
}

export function demoProfile(): Record<string, number> {
  return Object.fromEntries(FEATURES.map((feature) => [feature.name, feature.defaultValue]));
}

export interface Preset {
  id: string;
  label: string;
  description: string;
  overrides: Record<string, number>;
}

/** Illustrative edited profiles (not real students) for form presets. */
export const PRESETS: Preset[] = [
  {
    id: "median",
    label: "Median profile",
    description: "Typical starting values from the training data; the reference profile.",
    overrides: {},
  },
  {
    id: "higher",
    label: "Higher-risk example",
    description: "Three approved units and a 10/20 average; everything else at the median.",
    overrides: {
      "Curricular units 1st sem (approved)": 3,
      "Curricular units 1st sem (grade)": 10,
    },
  },
  {
    id: "lower",
    label: "Lower-risk example",
    description: "More approved units, higher grade, fees current, scholarship.",
    overrides: {
      "Curricular units 1st sem (approved)": 6,
      "Curricular units 1st sem (grade)": 16,
      "Curricular units 1st sem (evaluations)": 6,
      "Tuition fees up to date": 1,
      Debtor: 0,
      "Scholarship holder": 1,
    },
  },
];

export function presetProfile(preset: Preset): Record<string, number> {
  return { ...demoProfile(), ...preset.overrides };
}
