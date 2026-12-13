export interface FeatureSpec {
  name: string;
  kind: "numeric" | "categorical";
  defaultValue: number;
}

/**
 * The 30 end-of-1st-semester UCI #697 features, in schema order.
 * Defaults are locked-train medians (numeric) / modes (categorical codes),
 * computed for the demo form only — edit them before judging any output.
 */
export const FEATURES: FeatureSpec[] = [
  { name: "Marital status", kind: "categorical", defaultValue: 1 },
  { name: "Application mode", kind: "categorical", defaultValue: 1 },
  { name: "Application order", kind: "categorical", defaultValue: 1 },
  { name: "Course", kind: "categorical", defaultValue: 9500 },
  { name: "Daytime/evening attendance", kind: "categorical", defaultValue: 1 },
  { name: "Previous qualification", kind: "categorical", defaultValue: 1 },
  { name: "Previous qualification (grade)", kind: "numeric", defaultValue: 133.1 },
  { name: "Nacionality", kind: "categorical", defaultValue: 1 },
  { name: "Mother's qualification", kind: "categorical", defaultValue: 37 },
  { name: "Father's qualification", kind: "categorical", defaultValue: 37 },
  { name: "Mother's occupation", kind: "categorical", defaultValue: 9 },
  { name: "Father's occupation", kind: "categorical", defaultValue: 9 },
  { name: "Admission grade", kind: "numeric", defaultValue: 126.5 },
  { name: "Displaced", kind: "categorical", defaultValue: 1 },
  { name: "Educational special needs", kind: "categorical", defaultValue: 0 },
  { name: "Debtor", kind: "categorical", defaultValue: 0 },
  { name: "Tuition fees up to date", kind: "categorical", defaultValue: 1 },
  { name: "Gender", kind: "categorical", defaultValue: 0 },
  { name: "Scholarship holder", kind: "categorical", defaultValue: 0 },
  { name: "Age at enrollment", kind: "numeric", defaultValue: 20 },
  { name: "International", kind: "categorical", defaultValue: 0 },
  { name: "Curricular units 1st sem (credited)", kind: "numeric", defaultValue: 0 },
  { name: "Curricular units 1st sem (enrolled)", kind: "numeric", defaultValue: 6 },
  { name: "Curricular units 1st sem (evaluations)", kind: "numeric", defaultValue: 8 },
  { name: "Curricular units 1st sem (approved)", kind: "numeric", defaultValue: 5 },
  { name: "Curricular units 1st sem (grade)", kind: "numeric", defaultValue: 12.4 },
  { name: "Curricular units 1st sem (without evaluations)", kind: "numeric", defaultValue: 0 },
  { name: "Unemployment rate", kind: "numeric", defaultValue: 11.1 },
  { name: "Inflation rate", kind: "numeric", defaultValue: 1.4 },
  { name: "GDP", kind: "numeric", defaultValue: 0.32 },
];

export function demoProfile(): Record<string, number> {
  return Object.fromEntries(FEATURES.map((f) => [f.name, f.defaultValue]));
}

/** Illustrative edited profiles (not real students) for form presets. */
export const PRESETS: Record<string, Record<string, number>> = {
  "Median profile": {},
  "Higher-risk illustration": {
    "Curricular units 1st sem (approved)": 0,
    "Curricular units 1st sem (grade)": 5,
    "Curricular units 1st sem (evaluations)": 12,
    "Tuition fees up to date": 0,
    "Debtor": 1,
    "Scholarship holder": 0,
  },
  "Lower-risk illustration": {
    "Curricular units 1st sem (approved)": 6,
    "Curricular units 1st sem (grade)": 16,
    "Curricular units 1st sem (evaluations)": 6,
    "Tuition fees up to date": 1,
    "Debtor": 0,
    "Scholarship holder": 1,
  },
};
