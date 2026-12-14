/**
 * Dashboard copy dictionaries (Part 3: infrastructure + chrome/Predict;
 * Part 4 completes the remaining pages with the semantic glossary audit).
 *
 * English is the source copy. Arabic entries are semantic translations for
 * manual-entry UI use — technical terms (SHAP, API concepts, UCI codes)
 * keep their established form. Feature `name:` keys are API contract and
 * are never translated; only their display labels/hints are (see
 * `features` maps below, keyed by the exact API name).
 */

export type Lang = "en" | "ar";
export type Dir = "ltr" | "rtl";

export interface TabCopy {
  label: string;
  title: string;
  description: string;
}

export interface FeatureCopy {
  label: string;
  hint?: string;
}

export interface PredictCopy {
  panelEyebrow: string;
  panelTitle: string;
  panelDescription: string;
  unreachableTitle: string;
  unreachableBody: string;
  retryConnection: string;
  unavailableTitle: string;
  unavailableBody: string;
  checkingAvailability: string;
  presetsAria: string;
  resetDefaults: string;
  customProfile: string;
  scoreProfile: string;
  scoring: string;
  submitHint: string;
  emptyNote: string;
  resultEyebrow: string;
  resultTitle: string;
  fairnessTitle: string;
  fairnessBefore: string;
  fairnessVs: string;
  fairnessForNonHolders: string;
  fairnessFallback: string;
  fairnessClosing: string;
  caveatTitle: string;
  caveatBody: string;
  riskHigher: string;
  riskLower: string;
  estimatedRiskLabel: string;
  demoCutoff: (pct: string) => string;
  resultAria: (pct: string, cutoff: string) => string;
}

export interface Dict {
  skipToContent: string;
  pageEyebrow: string;
  tabsAria: string;
  brandSub: string;
  prototypeBadge: string;
  retry: string;
  languageToggleAria: string;
  themeToDark: string;
  themeToLight: string;
  connectionChecking: string;
  connectionConnected: string;
  connectionUnreachable: string;
  connectionPartial: (failedCount: number) => string;
  offlineTitle: string;
  tabs: Record<string, TabCopy>;
  chips: { fields: string; testHeldBack: string };
  footerLine1: string;
  footerLine2: string;
  errorBox: { defaultTitle: string; defaultHint: string };
  options: { yes: string; no: string; daytime: string; evening: string };
  groups: Record<string, { title: string; description: string }>;
  presets: Record<string, { label: string; description: string }>;
  features: Record<string, FeatureCopy>;
  predict: PredictCopy;
}

const enPredict: PredictCopy = {
  panelEyebrow: "Profile inputs",
  panelTitle: "Describe one student",
  panelDescription:
    "Fields start with typical values from the training data — change any of them. Presets are illustrative examples, not real students. Editing any field clears the previous score. Check each field's scale hint before scoring: grades are entered on their own scales, not as percentages.",
  unreachableTitle: "Cannot reach the API server.",
  unreachableBody:
    "Scoring needs the API, so it is paused until the connection is back. Check that the server is running, then retry. Read-only tabs may also be affected.",
  retryConnection: "Retry connection",
  unavailableTitle: "Scoring unavailable in this setup.",
  unavailableBody:
    "The API server is reachable, but it cannot prepare the scoring model because its local dataset or ML packages are missing. See the project README for setup. Read-only tabs still work.",
  checkingAvailability: "Checking predictor availability…",
  presetsAria: "Profile presets",
  resetDefaults: "Reset to defaults",
  customProfile: "Custom profile — edits are no longer the preset.",
  scoreProfile: "Score profile",
  scoring: "Scoring…",
  submitHint:
    "Scores one profile from the completed-semester record you entered. Nothing is stored.",
  emptyNote:
    "Enter a student's details manually (or pick a preset), then choose “Score profile” to see the estimated dropout risk.",
  resultEyebrow: "Result",
  resultTitle: "Estimated dropout risk",
  fairnessTitle: "Fairness disclosure",
  fairnessBefore:
    "In a fairness check, each training student's score came from a model that had not trained on that student. It found lower dropout recall for scholarship holders:",
  fairnessVs: "vs",
  fairnessForNonHolders: "for non-holders.",
  fairnessFallback:
    "The fairness check flags a scholarship-holder recall gap, using the same training-student method described on the Overview tab.",
  fairnessClosing:
    "Read the Overview fairness table before using any score. This demo is not a fairness certification.",
  caveatTitle: "A score is not a decision.",
  caveatBody:
    "The percentage is the model's risk estimate for this profile — not a measured fact and not a judgement about the student. Verify the underlying records and involve a human advisor before any action. Do not use this demo to rank or sanction students.",
  riskHigher: "At or above the demo cutoff · higher estimated risk",
  riskLower: "Below the demo cutoff · lower estimated risk",
  estimatedRiskLabel: "estimated dropout risk",
  demoCutoff: (pct) => `demo cutoff ${pct}%`,
  resultAria: (pct, cutoff) =>
    `Estimated dropout risk ${pct} percent. Demo cutoff ${cutoff} percent.`,
};

const arPredict: PredictCopy = {
  panelEyebrow: "بيانات تُدخل يدويًا",
  panelTitle: "أدخل بيانات طالب واحد",
  panelDescription:
    "تبدأ الحقول بقيم نموذجية من بيانات التدريب — يمكنك تغيير أي منها. الأمثلة الجاهزة توضيحية وليست طلابًا حقيقيين. تعديل أي حقل يمسح الدرجة السابقة. راجع تلميح مقياس كل حقل قبل التقدير: تُدخل الدرجات على مقياسها الخاص، لا كنسب مئوية.",
  unreachableTitle: "تعذّر الوصول إلى خادم الواجهة البرمجية.",
  unreachableBody:
    "يحتاج التقدير إلى الاتصال بالخادم، لذا توقف حتى يعود الاتصال. تحقق من تشغيل الخادم ثم حاول مرة أخرى. قد تتأثر التبويبات الأخرى أيضًا.",
  retryConnection: "إعادة الاتصال",
  unavailableTitle: "التقدير غير متاح في هذا الإعداد.",
  unavailableBody:
    "الخادم متاح، لكنه لا يستطيع تجهيز نموذج التقدير لأن بياناته المحلية أو حزم تعلم الآلة مفقودة. راجع دليل المشروع README للإعداد. التبويبات الأخرى ما تزال تعمل.",
  checkingAvailability: "جارٍ التحقق من توفر نموذج التقدير…",
  presetsAria: "أمثلة جاهزة للملف",
  resetDefaults: "استعادة القيم الافتراضية",
  customProfile: "ملف مخصص — التعديلات لم تعد المثال الجاهز.",
  scoreProfile: "قدّر المخاطر",
  scoring: "جارٍ التقدير…",
  submitHint: "يقدّر ملفًا واحدًا من سجل الفصل المكتمل الذي أدخلته. لا يُحفظ شيء.",
  emptyNote:
    "أدخل بيانات طالب يدويًا (أو اختر مثالًا جاهزًا)، ثم اختر «قدّر المخاطر» لعرض تقدير مخاطر التسرب.",
  resultEyebrow: "النتيجة",
  resultTitle: "تقدير مخاطر التسرب",
  fairnessTitle: "إفصاح العدالة",
  fairnessBefore:
    "في فحص للعدالة، جاءت درجة كل طالب في التدريب من نموذج لم يتدرب على ذلك الطالب. وجد الفحص انخفاضًا في نسبة اكتشاف المنقطعين الحاصلين على منح:",
  fairnessVs: "مقابل",
  fairnessForNonHolders: "لغير الحاصلين على منح.",
  fairnessFallback:
    "يشير فحص العدالة إلى فجوة في اكتشاف المنقطعين الحاصلين على منح، باستخدام أسلوب الطلاب التدريبي نفسه الموضح في تبويب النظرة العامة.",
  fairnessClosing:
    "اقرأ جدول العدالة في تبويب النظرة العامة قبل استخدام أي درجة. هذه التجربة ليست شهادة عدالة.",
  caveatTitle: "الدرجة ليست قرارًا.",
  caveatBody:
    "النسبة المئوية هي تقدير النموذج لمخاطر هذا الملف — ليست حقيقة مقاسة ولا حكمًا على الطالب. تحقق من السجلات الأساسية وأشرك مستشارًا بشريًا قبل أي إجراء. لا تستخدم هذه التجربة لترتيب الطلاب أو معاقبتهم.",
  riskHigher: "عند حد العرض التجريبي أو فوقه · تقدير مخاطر أعلى",
  riskLower: "دون حد العرض التجريبي · تقدير مخاطر أقل",
  estimatedRiskLabel: "تقدير مخاطر التسرب",
  demoCutoff: (pct) => `حد العرض التجريبي ${pct}%`,
  resultAria: (pct, cutoff) => `تقدير مخاطر التسرب ${pct} بالمئة. حد العرض التجريبي ${cutoff} بالمئة.`,
};

const en: Dict = {
  skipToContent: "Skip to content",
  pageEyebrow: "Phase 4 · early warning from the completed-semester record",
  tabsAria: "Dashboard sections",
  brandSub: "Student analytics",
  prototypeBadge: "Research prototype",
  retry: "Retry",
  languageToggleAria: "Switch language to Arabic",
  themeToDark: "Dark",
  themeToLight: "Light",
  connectionChecking: "Connecting…",
  connectionConnected: "API connected",
  connectionUnreachable: "API unreachable",
  connectionPartial: (failedCount) =>
    `${failedCount} endpoint${failedCount === 1 ? "" : "s"} unavailable`,
  offlineTitle: "Cannot reach the API",
  tabs: {
    overview: {
      label: "Overview",
      title: "Study overview",
      description:
        "Dropout early warning at the end of the first semester, with the cost-aware model choice and subgroup screening in one place.",
    },
    performance: {
      label: "Performance",
      title: "Performance & cost",
      description:
        "Locked-split metrics, the cost-aware selection rule, and the RQ1/RQ2 experiments.",
    },
    explanations: {
      label: "Explanations",
      title: "Explanations",
      description:
        "Global SHAP importance, refit stability, and signed drivers for illustrative cases.",
    },
    predict: {
      label: "Predict",
      title: "Score a demo profile",
      description:
        "Enter one student's details manually to see the model's estimated dropout risk. Nothing is stored.",
    },
  },
  chips: { fields: "30 profile fields", testHeldBack: "test data held back" },
  footerLine1:
    "production-oriented research prototype · scores are associational, not causal, and not automated decisions.",
  footerLine2:
    "Data: saved Phase 2–4 report tables · scores use the completed-semester record entered in Predict · see the project reports for the underlying evidence.",
  errorBox: {
    defaultTitle: "Something went wrong",
    defaultHint:
      "Start the API server, then retry. (See the project README for the exact setup command.)",
  },
  options: { yes: "Yes", no: "No", daytime: "Daytime", evening: "Evening" },
  groups: {},
  presets: {},
  features: {},
  predict: enPredict,
};

const ar: Dict = {
  skipToContent: "تخطَّ إلى المحتوى الرئيسي",
  pageEyebrow: "المرحلة 4 · إنذار مبكر من سجل الفصل المكتمل",
  tabsAria: "أقسام لوحة التحكم",
  brandSub: "تحليلات الطلاب",
  prototypeBadge: "نموذج بحثي تجريبي",
  retry: "إعادة المحاولة",
  languageToggleAria: "التبديل إلى الإنجليزية",
  themeToDark: "داكن",
  themeToLight: "فاتح",
  connectionChecking: "جارٍ الاتصال…",
  connectionConnected: "الخادم متصل",
  connectionUnreachable: "تعذّر الوصول إلى الخادم",
  connectionPartial: (failedCount) =>
    failedCount === 1 ? "خدمة واحدة غير متاحة" : `${failedCount} من الخدمات غير متاحة`,
  offlineTitle: "تعذّر الوصول إلى الخادم",
  tabs: {
    overview: {
      label: "نظرة عامة",
      title: "نظرة عامة على الدراسة",
      description:
        "إنذار مبكر بالتسرب من الدراسة في نهاية الفصل الأول، مع اختيار النموذج المراعي للتكلفة وفحص الفئات الفرعية في مكان واحد.",
    },
    performance: {
      label: "الأداء",
      title: "الأداء والتكلفة",
      description:
        "مقاييس الأداء على مجموعة الاختبار المحجوبة، وقاعدة اختيار النموذج المراعية للتكلفة، وتجربتا RQ1 وRQ2.",
    },
    explanations: {
      label: "التفسير",
      title: "التفسيرات",
      description:
        "أهمية SHAP العامة، واستقرارها عند إعادة التدريب، والعوامل المؤثرة في حالات توضيحية.",
    },
    predict: {
      label: "التنبؤ",
      title: "تقدير مخاطر طالب تجريبي",
      description:
        "أدخل بيانات طالب واحد يدويًا لعرض تقدير النموذج لمخاطر التسرب. لا يُحفظ شيء.",
    },
  },
  chips: { fields: "30 حقلًا في الملف", testHeldBack: "بيانات الاختبار النهائية محجوبة عن التدريب" },
  footerLine1:
    "نموذج بحثي أولي موجّه للإنتاج · الدرجات تقديرات ارتباطية، ليست سببية ولا قرارات آلية.",
  footerLine2:
    "البيانات: جداول تقارير محفوظة من المراحل 2–4 · تستخدم الدرجات سجل الفصل المكتمل المدخل في التنبؤ · راجع تقارير المشروع للدليل الأساسي.",
  errorBox: {
    defaultTitle: "حدث خطأ ما",
    defaultHint:
      "شغّل خادم الواجهة البرمجية، ثم حاول مرة أخرى. (راجع دليل المشروع README لمعرفة أمر الإعداد الدقيق.)",
  },
  options: { yes: "نعم", no: "لا", daytime: "نهاري", evening: "مسائي" },
  groups: {
    background: {
      title: "خلفية الطالب",
      description: "من هو الطالب عند الالتحاق. تُعرض الرموز كما هي مخزنة في بيانات UCI #697.",
    },
    application: {
      title: "التقديم والدراسة السابقة",
      description: "كيف تقدّم الطالب ومؤهله السابق.",
    },
    family: {
      title: "تعليم الأسرة",
      description: "رموز مؤهلات الوالدين ومهنتيهما.",
    },
    finance: {
      title: "الرسوم والتمويل",
      description: "المنحة وحالة الدين وما إذا كانت الرسوم الدراسية محدثة الدفع.",
    },
    semester: {
      title: "أداء أحدث فصل دراسي",
      description: "الوحدات الدراسية للفصل المكتمل الذي تدخله. استخدم أعداد ذلك الفصل ومعدّله.",
    },
    context: {
      title: "السياق الاقتصادي الكلي",
      description: "مؤشرات على مستوى الدفعة؛ لا تصف طالبًا بعينه.",
    },
  },
  presets: {
    median: {
      label: "الملف الوسيط",
      description: "قيم بدء نموذجية من بيانات التدريب؛ وهو الملف المرجعي.",
    },
    higher: {
      label: "مثال أعلى مخاطرة",
      description: "ثلاث وحدات منجزة ومعدل 10/20؛ والباقي عند القيم النموذجية.",
    },
    lower: {
      label: "مثال أقل مخاطرة",
      description: "وحدات منجزة أكثر ومعدل أعلى ورسوم محدثة وحصول على منحة.",
    },
  },
  features: {
    "Marital status": { label: "الحالة الاجتماعية", hint: "رمز UCI، عدد صحيح 1–6" },
    Gender: { label: "الجنس", hint: "رمز UCI كما هو مخزن، 0 أو 1؛ لا يُؤكَّد معناه" },
    "Age at enrollment": { label: "العمر عند الالتحاق", hint: "سنوات كاملة · أعمار البيانات: 17–70" },
    Nacionality: {
      label: "الجنسية",
      hint: "رمز جنسية UCI (عدد صحيح) — أدخل الرمز لا اسم البلد",
    },
    International: { label: "طالب دولي" },
    Displaced: { label: "نازح" },
    "Educational special needs": { label: "احتياجات تعليمية خاصة" },
    "Application mode": { label: "طريقة التقديم", hint: "رمز UCI (عدد صحيح) — أدخل الرمز" },
    "Application order": { label: "ترتيب التقديم", hint: "ترتيب التفضيل: عدد صحيح 0–9" },
    Course: {
      label: "البرنامج الدراسي",
      hint: "رمز البرنامج UCI (عدد صحيح، مثال 9500) — أدخل الرمز لا الاسم",
    },
    "Daytime/evening attendance": { label: "الحضور" },
    "Previous qualification": { label: "المؤهل السابق", hint: "رمز UCI (عدد صحيح) — أدخل الرمز" },
    "Previous qualification (grade)": {
      label: "معدل المؤهل السابق",
      hint: "مقياس 0–200 (ليس 0–100): نتيجة 70% تُدخل 140 · نطاق البيانات: 95–190",
    },
    "Admission grade": {
      label: "معدل القبول",
      hint: "مقياس 0–200 (ليس 0–100): نتيجة 63% تُدخل 126 · نطاق البيانات: 95–190",
    },
    "Mother's qualification": {
      label: "مؤهل الأم",
      hint: "رمز UCI (عدد صحيح) — أدخل الرمز",
    },
    "Father's qualification": {
      label: "مؤهل الأب",
      hint: "رمز UCI (عدد صحيح) — أدخل الرمز",
    },
    "Mother's occupation": { label: "مهنة الأم", hint: "رمز UCI (عدد صحيح) — أدخل الرمز" },
    "Father's occupation": { label: "مهنة الأب", hint: "رمز UCI (عدد صحيح) — أدخل الرمز" },
    "Scholarship holder": { label: "حاصل على منحة" },
    Debtor: { label: "عليه ديون رسوم" },
    "Tuition fees up to date": { label: "الرسوم الدراسية محدثة الدفع" },
    "Curricular units 1st sem (credited)": {
      label: "وحدات محتسبة من دراسة سابقة",
      hint: "عدد صحيح للفصل الذي تدخله · نطاق البيانات: 0–20",
    },
    "Curricular units 1st sem (enrolled)": {
      label: "الوحدات المسجل بها",
      hint: "عدد صحيح للفصل الذي تدخله · نطاق البيانات: 0–26",
    },
    "Curricular units 1st sem (evaluations)": {
      label: "عدد التقييمات",
      hint: "عدد صحيح للفصل الذي تدخله · نطاق البيانات: 0–45",
    },
    "Curricular units 1st sem (approved)": {
      label: "الوحدات المنجزة بنجاح",
      hint: "عدد صحيح للفصل الذي تدخله · نطاق البيانات: 0–26",
    },
    "Curricular units 1st sem (grade)": {
      label: "المعدل الفصلي",
      hint: "مقياس 0–20 (ليس 0–100): معدل 65% يُدخل 13 · أدخل 0 إن لم يُسجل معدل",
    },
    "Curricular units 1st sem (without evaluations)": {
      label: "وحدات بلا تقييمات",
      hint: "عدد صحيح للفصل الذي تدخله · نطاق البيانات: 0–12",
    },
    "Unemployment rate": {
      label: "معدل البطالة",
      hint: "بالمئة (0–100) · نطاق البيانات: 7.6–16.2",
    },
    "Inflation rate": {
      label: "معدل التضخم",
      hint: "بالمئة سنويًا (يمكن أن يكون سالبًا) · نطاق البيانات: −0.8–3.7",
    },
    GDP: {
      label: "نمو الناتج المحلي",
      hint: "بالمئة سنويًا (يمكن أن يكون سالبًا) · نطاق البيانات: −4.06–3.51",
    },
  },
  predict: arPredict,
};

export const translations: Record<Lang, Dict> = { en, ar };

export function dirOf(lang: Lang): Dir {
  return lang === "ar" ? "rtl" : "ltr";
}
