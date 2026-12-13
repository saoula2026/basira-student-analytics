export type FeatureKind = "numeric" | "categorical" | "binary";

export type GroupId =
  | "background"
  | "application"
  | "family"
  | "finance"
  | "semester"
  | "context";

export interface FeatureOption {
  value: number;
  label: string;
}

export interface FeatureSpec {
  /** Exact UCI #697 column name expected by the API. */
  name: string;
  label: string;
  kind: FeatureKind;
  defaultValue: number;
  group: GroupId;
  hint?: string;
  unit?: string;
  options?: FeatureOption[];
}

export interface FeatureGroup {
  id: GroupId;
  title: string;
  description: string;
}

const YES_NO: FeatureOption[] = [
  { value: 1, label: "Yes" },
  { value: 0, label: "No" },
];

const ATTENDANCE: FeatureOption[] = [
  { value: 1, label: "Daytime" },
  { value: 0, label: "Evening" },
];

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
    title: "First-semester performance",
    description: "Curricular units at the prediction point (end of the 1st semester).",
  },
  {
    id: "context",
    title: "Macroeconomic context",
    description: "Cohort-level indicators; they do not describe an individual student.",
  },
];

/**
 * The 30 end-of-1st-semester UCI #697 features, grouped for the demo form.
 * Defaults are locked-train medians (numeric) / modes (categorical codes).
 * Binary meanings are the documented UCI 0/1 flags; the Gender coding is not
 * asserted because the dataset documentation is ambiguous.
 */
export const FEATURES: FeatureSpec[] = [
  {
    name: "Marital status",
    label: "Marital status",
    kind: "categorical",
    defaultValue: 1,
    group: "background",
    hint: "UCI code (1–6)",
  },
  {
    name: "Gender",
    label: "Gender",
    kind: "categorical",
    defaultValue: 0,
    group: "background",
    hint: "UCI code as stored; semantics not asserted",
  },
  {
    name: "Age at enrollment",
    label: "Age at enrollment",
    kind: "numeric",
    defaultValue: 20,
    group: "background",
    unit: "years",
  },
  {
    name: "Nacionality",
    label: "Nationality",
    kind: "categorical",
    defaultValue: 1,
    group: "background",
    hint: "UCI code (column is spelled Nacionality)",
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
    hint: "UCI code",
  },
  {
    name: "Application order",
    label: "Application order",
    kind: "categorical",
    defaultValue: 1,
    group: "application",
    hint: "Preference order (UCI code)",
  },
  {
    name: "Course",
    label: "Course",
    kind: "categorical",
    defaultValue: 9500,
    group: "application",
    hint: "UCI course code",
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
    hint: "UCI code",
  },
  {
    name: "Previous qualification (grade)",
    label: "Previous qualification grade",
    kind: "numeric",
    defaultValue: 133.1,
    group: "application",
    hint: "0–200 scale",
  },
  {
    name: "Admission grade",
    label: "Admission grade",
    kind: "numeric",
    defaultValue: 126.5,
    group: "application",
    hint: "0–200 scale",
  },
  {
    name: "Mother's qualification",
    label: "Mother's qualification",
    kind: "categorical",
    defaultValue: 37,
    group: "family",
    hint: "UCI code",
  },
  {
    name: "Father's qualification",
    label: "Father's qualification",
    kind: "categorical",
    defaultValue: 37,
    group: "family",
    hint: "UCI code",
  },
  {
    name: "Mother's occupation",
    label: "Mother's occupation",
    kind: "categorical",
    defaultValue: 9,
    group: "family",
    hint: "UCI code",
  },
  {
    name: "Father's occupation",
    label: "Father's occupation",
    kind: "categorical",
    defaultValue: 9,
    group: "family",
    hint: "UCI code",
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
    hint: "1st semester",
  },
  {
    name: "Curricular units 1st sem (enrolled)",
    label: "Enrolled units",
    kind: "numeric",
    defaultValue: 6,
    group: "semester",
    hint: "1st semester",
  },
  {
    name: "Curricular units 1st sem (evaluations)",
    label: "Evaluations",
    kind: "numeric",
    defaultValue: 8,
    group: "semester",
    hint: "1st semester count",
  },
  {
    name: "Curricular units 1st sem (approved)",
    label: "Approved units",
    kind: "numeric",
    defaultValue: 5,
    group: "semester",
    hint: "1st semester count",
  },
  {
    name: "Curricular units 1st sem (grade)",
    label: "Average grade",
    kind: "numeric",
    defaultValue: 12.4,
    group: "semester",
    hint: "1st semester, 0–20 scale",
  },
  {
    name: "Curricular units 1st sem (without evaluations)",
    label: "Units without evaluations",
    kind: "numeric",
    defaultValue: 0,
    group: "semester",
    hint: "1st semester count",
  },
  {
    name: "Unemployment rate",
    label: "Unemployment rate",
    kind: "numeric",
    defaultValue: 11.1,
    group: "context",
    unit: "%",
  },
  {
    name: "Inflation rate",
    label: "Inflation rate",
    kind: "numeric",
    defaultValue: 1.4,
    group: "context",
    unit: "%",
  },
  {
    name: "GDP",
    label: "GDP growth",
    kind: "numeric",
    defaultValue: 0.32,
    group: "context",
    unit: "%",
  },
];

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
    description: "Locked-train medians and modes; the reference profile.",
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
