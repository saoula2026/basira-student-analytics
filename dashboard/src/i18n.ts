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
  notProvided: string;
  resultAdvisory: string;
  imputedNotice: (count: number) => string;
  nearThresholdNotice: string;
  unsupportedNotice: (count: number) => string;
  probabilityPolicyNote: string;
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
  apiErrors: {
    unreachable: string;
    unavailable: string;
    rejected: string;
    http: (status: number) => string;
  };
  options: { yes: string; no: string; daytime: string; evening: string };
  groups: Record<string, { title: string; description: string }>;
  presets: Record<string, { label: string; description: string }>;
  features: Record<string, FeatureCopy>;
  predict: PredictCopy;
  shared: {
    noData: string;
    dataTableAria: string;
    costChart: {
      aria: string;
      empty: string;
      axisX: string;
      axisY: string;
      figcaption: string;
      pointTitle: (model: string, ratio: number, value: string) => string;
    };
  };
  overview: {
    statsAria: string;
    selectedModelLabel: string;
    selectedSub: (size: string, fitSeconds: string) => string;
    costAwareRule: string;
    cvLabel: string;
    cvSub: string;
    testLabel: string;
    testSub: string;
    predictorLabel: string;
    checking: string;
    ready: string;
    unavailable: string;
    predictorReadySub: string;
    predictorUnavailableSub: string;
    summaryUnavailableTitle: string;
    summaryUnavailableHint: string;
    findingsEyebrow: string;
    findingsTitle: string;
    findingsDescription: string;
    findings: { tag: string; title: string; body: string }[];
    fairnessEyebrow: string;
    fairnessTitle: string;
    fairnessDescription: string;
    scholarshipFlag: string;
    calloutLabel: string;
    calloutVs: (pct: string) => string;
    calloutBody: string;
    fairnessCaption: string;
    fairnessColumns: {
      attribute: string;
      group: string;
      n: string;
      prevalence: string;
      precision: string;
      recall: string;
    };
    tableNote: string;
    caveatTitle: string;
    caveatBody: string;
  };
  performance: {
    jumpAria: string;
    jumpMetrics: string;
    jumpCost: string;
    jumpRq1: string;
    jumpRq2: string;
    errorTitle: string;
    errorHint: string;
    metricsEyebrow: string;
    metricsTitle: string;
    metricsDescription: string;
    metricsCaption: string;
    columns: Record<string, string>;
    selectedChip: string;
    costTitle: string;
    costDescription: string;
    frontierCaption: string;
    costNote: string;
    showAllRatios: string;
    costTableCaption: string;
    rq1Title: string;
    rq1Description: string;
    rq1Note: string;
    rq2Title: string;
    rq2Description: string;
    rq2Caption: string;
    rq2NoteBefore: string;
    rq2NoteAfter: string;
    caveatTitle: string;
    caveatBody: string;
    detectors: Record<string, string>;
    scenarioText: (source: string, target: string, sensitivity: boolean) => string;
  };
  explanations: {
    errorTitle: string;
    errorHint: string;
    globalEyebrow: string;
    globalTitle: string;
    globalDescription: string;
    modelSelectLabel: string;
    emptyGlobal: string;
    topNote: string;
    stabilityEyebrow: string;
    stabilityTitle: string;
    stabilityDescription: string;
    stabilityCaption: string;
    columns: Record<string, string>;
    localEyebrow: string;
    localTitle: string;
    localDescription: string;
    caseSelectLabel: string;
    noCases: string;
    testRow: (position: string) => string;
    pushesUp: string;
    pushesDown: string;
    casesNote: string;
    caveatTitle: string;
    caveatBody: string;
    caseCategories: Record<string, string>;
  };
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
  notProvided: "Not provided — use dataset baseline",
  resultAdvisory:
    "Model-assisted estimate to support human review — it does not replace it. See the Overview tab for subgroup fairness metrics.",
  imputedNotice: (count) =>
    `${count} field${count === 1 ? "" : "s"} omitted and filled with dataset baseline values. Estimates based on fewer provided fields are less precise.`,
  nearThresholdNotice:
    "Near the demo cutoff: treat this estimate as uncertain — small input changes could flip the label. The percentage is the model's probability estimate; the 50% cutoff is only a demo decision policy.",
  unsupportedNotice: (count) =>
    `Unsupported input: ${count} field${count === 1 ? "" : "s"} had values unseen in the training data and were ignored by the model. Treat this score with extra caution.`,
  probabilityPolicyNote:
    "The percentage estimates dropout risk at the end-of-first-semester prediction point. The cutoff only turns that estimate into a demo label — it is not part of the probability.",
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
  notProvided: "غير متوفر — استخدام القيمة المرجعية",
  resultAdvisory:
    "تقدير بمساعدة النموذج لدعم المراجعة البشرية ولا يحل محلها. راجع تبويب النظرة العامة لمقاييس عدالة الفئات الفرعية.",
  imputedNotice: (count) =>
    count === 1
      ? "حقل واحد لم يُقدَّم واستُخدمت قيمته المرجعية. التقديرات بحقول مقدمة أقل تكون أقل دقة."
      : count === 2
        ? "حقلان لم يُقدَّما واستُخدمت قيمهما المرجعية. التقديرات بحقول مقدمة أقل تكون أقل دقة."
        : `${count} حقول لم تُقدَّم واستُخدمت قيمها المرجعية. التقديرات بحقول مقدمة أقل تكون أقل دقة.`,
  nearThresholdNotice:
    "قريب من حدّ العرض التجريبي: تعامل مع هذا التقدير بحذر — تغيّرات صغيرة في المدخلات قد تقلب التصنيف. النسبة المئوية تقدير احتمالي من النموذج، وحدّ ٥٠٪ سياسة قرار للعرض التجريبي فقط.",
  unsupportedNotice: (count) =>
    `مدخلات غير مدعومة (${count}): حقول بقيم لم تظهر في بيانات التدريب وتجاهلها النموذج. تعامل مع هذه الدرجة بحذر إضافي.`,
  probabilityPolicyNote:
    "تقدّر النسبة المئوية مخاطر التسرب عند نقطة التنبؤ في نهاية الفصل الأول. يحول حدّ القرار هذا التقدير إلى تصنيف تجريبي فقط — وهو ليس جزءًا من الاحتمال.",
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
  apiErrors: {
    unreachable: "Cannot reach the API server. Check that it is running, then retry.",
    unavailable:
      "Scoring is unavailable right now: the server cannot prepare the model. Your profile was not scored.",
    rejected: "The server did not accept some inputs. Check the hint under each field and try again.",
    http: (status) => `The API could not complete this request (${status}).`,
  },
  options: { yes: "Yes", no: "No", daytime: "Daytime", evening: "Evening" },
  groups: {},
  presets: {},
  features: {},
  predict: enPredict,
  shared: {
    noData: "No data available from the API yet.",
    dataTableAria: "Data table",
    costChart: {
      aria: "Cost per 1,000 students by false-negative to false-positive cost ratio",
      empty: "No cost rows available from the API yet.",
      axisX: "FN:FP cost ratio",
      axisY: "Cost per 1,000 students (FP = 1)",
      figcaption:
        "Y-axis is zoomed to the observed range so small differences stay visible; exact values are in the table. Costs are relative units, not money.",
      pointTitle: (model, ratio, value) => `${model} at ${ratio}:1 — ${value}`,
    },
  },
  overview: {
    statsAria: "Key study indicators",
    selectedModelLabel: "Selected model (RQ3)",
    selectedSub: (size, fitSeconds) => `${size} parameters · ${fitSeconds} s fit`,
    costAwareRule: "Cost-aware 1-std rule",
    cvLabel: "CV macro-F1",
    cvSub: "3×5 repeated stratified CV, train only",
    testLabel: "Test macro-F1",
    testSub: "Held-back test students · 50% cutoff",
    predictorLabel: "Predictor",
    checking: "Checking…",
    ready: "Ready",
    unavailable: "Unavailable",
    predictorReadySub: "Scoring model available on this server",
    predictorUnavailableSub: "Scoring model not available on this server",
    summaryUnavailableTitle: "Summary unavailable",
    summaryUnavailableHint:
      "The page needs the API for summary and fairness data. Start the API server, then retry.",
    findingsEyebrow: "Research questions",
    findingsTitle: "What the study found",
    findingsDescription:
      "Four results from Phases 2–3, each tied to a report table you can inspect.",
    findings: [
      {
        tag: "RQ1",
        title: "Outliers do not need removing",
        body: "Isolation Forest and PCA + DBSCAN removal stay within fold noise (Δ macro-F1 ≤ 0.001). Flag at-risk rows; do not delete them by default.",
      },
      {
        tag: "RQ2",
        title: "Transfer drops, so no merge",
        body: "Cross-dataset macro-F1 is 0.802 (UCI → OULAD) and 0.770 (OULAD → UCI), vs 0.824 / 0.815 within dataset. Evaluated across, never merged.",
      },
      {
        tag: "RQ3",
        title: "Complexity buys no clear gain",
        body: "The cheapest eligible model — Logistic Regression — wins under the 1-standard-deviation rule. The cost frontier is shown on the Performance tab.",
      },
      {
        tag: "RQ4 / RQ5",
        title: "Explanations are stable, not causal",
        body: "First-semester approved units dominate SHAP rankings across refit seeds. Explanations prompt human review; they do not prove what causes dropout.",
      },
    ],
    fairnessEyebrow: "Fairness screen",
    fairnessTitle: "Subgroup recall is not uniform",
    fairnessDescription:
      "Each training student's score came from a model that had not trained on that student, using a 50% cutoff. Screening only — not a fairness certification.",
    scholarshipFlag: "Scholarship gap flagged",
    calloutLabel: "Dropout recall · scholarship holders",
    calloutVs: (pct) => `vs ${pct} for non-holders`,
    calloutBody:
      "The model misses more scholarship-holding dropouts at the 50% cutoff. This is a screening finding from the training-student check above; it does not justify using different cutoffs for different groups or any automated action.",
    fairnessCaption: "Dropout precision and recall by subgroup (training-student check, 50% cutoff)",
    fairnessColumns: {
      attribute: "Attribute",
      group: "Group",
      n: "n",
      prevalence: "Prevalence",
      precision: "Precision",
      recall: "Recall",
    },
    tableNote:
      "Group values are shown as stored in UCI #697; this demo does not redefine their semantics. The fairness runner suppresses groups with fewer than 30 rows or a single class. Gender coding is deliberately not labelled.",
    caveatTitle: "Scope.",
    caveatBody:
      "Basira is a production-oriented research prototype. Scores are associational model outputs at the end-of-first-semester prediction point — not causal effects, not a fairness certificate, and not automated decisions about students.",
  },
  performance: {
    jumpAria: "Performance sections",
    jumpMetrics: "Test metrics",
    jumpCost: "Cost frontier",
    jumpRq1: "RQ1 outliers",
    jumpRq2: "RQ2 transfer",
    errorTitle: "Some performance tables could not load",
    errorHint:
      "Sections load independently, so any table above with data is current. Retry this page, or check the API logs for the failing endpoint.",
    metricsEyebrow: "Locked split",
    metricsTitle: "Test metrics",
    metricsDescription:
      "One evaluation per model on the Phase 2 test split. Bootstrap confidence intervals overlap, so this split cannot rank models decisively.",
    metricsCaption: "Phase 2 test metrics (threshold 0.5)",
    columns: {
      model: "Model",
      macroF1CI: "Macro-F1 (95% CI)",
      prAucCI: "PR-AUC (95% CI)",
      rocAuc: "ROC-AUC",
      dropoutRecall: "Dropout recall",
      fitS: "Fit (s)",
      cvMacroF1: "CV macro-F1",
      cvStd: "CV std",
      parameters: "Parameters",
      cost11: "Cost 1:1",
      cost101: "Cost 10:1",
      rule: "Rule",
      fnfp: "FN:FP",
      costPer1000: "Cost / 1,000",
      policy: "Policy",
      std: "Std",
      removed: "Removed",
      scenario: "Scenario",
      train: "Train",
      test: "Test",
      macroF1: "Macro-F1",
      prAuc: "PR-AUC",
    },
    selectedChip: "Selected",
    costTitle: "Cost frontier",
    costDescription:
      "Relative cost per 1,000 students for each false-negative : false-positive cost assumption (FP = 1). The crossover is the decision-relevant part.",
    frontierCaption: "Cost-aware selection table (baseline variants)",
    costNote:
      "Cheapest depends on the assumption: Random Forest at 1:1, Logistic Regression at ≥3:1. Costs are relative units, not money. The selected row is the cheapest model within one standard deviation of the best CV macro-F1.",
    showAllRatios: "Show all FN:FP ratios",
    costTableCaption: "Cost per 1,000 students for every ratio and baseline model",
    rq1Title: "Does outlier removal help?",
    rq1Description:
      "Repeated-CV macro-F1 under no removal, Isolation Forest, and PCA + DBSCAN. Detectors are fitted inside each training fold.",
    rq1Note:
      "Every policy stays within fold noise (Δ macro-F1 ≤ 0.001). The honest conclusion is “no measured improvement from removal”; flagging at-risk rows is the safer default.",
    rq2Title: "Does the model transfer across datasets?",
    rq2Description:
      "Five harmonized features only; preprocessing is fitted on the source training split. UCI and OULAD were never merged.",
    rq2Caption: "Within-dataset vs cross-dataset transfer (primary target)",
    rq2NoteBefore:
      "Transfer drops modestly (macro-F1 0.802 UCI → OULAD, 0.770 OULAD → UCI). Sensitivity rows change the OULAD",
    rq2NoteAfter:
      "label handling; read them as a robustness check, not a second headline result.",
    caveatTitle: "How to read this tab.",
    caveatBody:
      "Test metrics are one locked-split evaluation, not a ranking contest. CV stability and the cost assumption are the safer comparison. No number here is a causal effect.",
    detectors: {
      none: "No removal",
      isolation_forest: "Isolation Forest",
      pca_dbscan: "PCA + DBSCAN",
    },
    scenarioText: (source, target, sensitivity) =>
      `${source.toUpperCase()} → ${target.toUpperCase()}${sensitivity ? " (sensitivity)" : ""}`,
  },
  explanations: {
    errorTitle: "Some explanation data could not load",
    errorHint:
      "Sections load independently, so stability and local cases can still be current. Retry, or check the API logs for the failing endpoint.",
    globalEyebrow: "RQ4 · global",
    globalTitle: "What drives the model overall?",
    globalDescription:
      "Mean absolute SHAP per original feature (one-hot columns are summed signed per student, then averaged). Magnitudes compare within a model, not across model families.",
    modelSelectLabel: "Model",
    emptyGlobal: "Global importance data is unavailable. Use Retry above.",
    topNote:
      "Top 12 features by mean |SHAP|. First-semester approved units dominate; that is a property of this fitted model at this prediction point, not a causal claim.",
    stabilityEyebrow: "RQ4 · stability",
    stabilityTitle: "Do rankings survive refits?",
    stabilityDescription:
      "Spearman correlation of global feature rankings between two refit seeds. Values near 1 mean the explanation is stable across reruns.",
    stabilityCaption: "Rank stability across refit seeds",
    columns: {
      model: "Model",
      seedA: "Seed A",
      seedB: "Seed B",
      spearman: "Spearman rank correlation",
    },
    localEyebrow: "RQ5 · local",
    localTitle: "Why did this case score the way it did?",
    localDescription:
      "Signed SHAP contributions for illustrative test cases, selected by fixed criteria. Positive bars push the dropout score up; negative bars push it down.",
    caseSelectLabel: "Case",
    noCases: "No local cases available from the API yet.",
    testRow: (position) => `test row ${position}`,
    pushesUp: "pushes dropout up",
    pushesDown: "pushes dropout down",
    casesNote:
      "Cases are extreme anecdotes chosen by fixed criteria — not a representative sample, and not evidence that changing a feature would change the outcome.",
    caveatTitle: "SHAP is not causality.",
    caveatBody:
      "Explanations describe the fitted model, not the dropout process. Correlated first-semester variables share credit across models, and sensitive or proxy attributes must never be used to justify differential treatment.",
    caseCategories: {
      highest_risk: "Highest risk",
      borderline_risk: "Borderline risk",
      lowest_risk: "Lowest risk",
    },
  },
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
    failedCount === 1
      ? "خدمة واحدة غير متاحة"
      : failedCount === 2
        ? "خدمتان غير متاحتان"
        : failedCount >= 3 && failedCount <= 10
          ? `${failedCount} خدمات غير متاحة`
          : `${failedCount} خدمة غير متاحة`,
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
  apiErrors: {
    unreachable: "تعذّر الوصول إلى خادم الواجهة البرمجية. تحقق من تشغيله ثم حاول مرة أخرى.",
    unavailable: "التقدير غير متاح حاليًا: لا يستطيع الخادم تجهيز النموذج. لم تُقدَّر بياناتك.",
    rejected: "رفض الخادم بعض المدخلات. راجع التلميح أسفل كل حقل وحاول مرة أخرى.",
    http: (status) => `تعذّر على الخادم إتمام هذا الطلب (${status}).`,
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
    Gender: { label: "الجنس", hint: "1 = ذكر، 0 = أنثى (دليل UCI)" },
    "Age at enrollment": { label: "العمر عند الالتحاق", hint: "سنوات كاملة · أعمار البيانات: 17–70" },
    Nacionality: {
      label: "الجنسية",
      hint: "رمز جنسية UCI — اختر من القائمة",
    },
    International: { label: "طالب دولي" },
    Displaced: { label: "نازح" },
    "Educational special needs": { label: "احتياجات تعليمية خاصة" },
    "Application mode": { label: "طريقة التقديم", hint: "رمز UCI — اختر من القائمة" },
    "Application order": { label: "ترتيب التقديم", hint: "ترتيب التفضيل: عدد صحيح 0–9" },
    Course: {
      label: "البرنامج الدراسي",
      hint: "رمز البرنامج UCI — اختر من القائمة",
    },
    "Daytime/evening attendance": { label: "الحضور" },
    "Previous qualification": { label: "المؤهل السابق", hint: "رمز UCI — اختر من القائمة" },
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
      hint: "رمز UCI — اختر من القائمة",
    },
    "Father's qualification": {
      label: "مؤهل الأب",
      hint: "رمز UCI — اختر من القائمة",
    },
    "Mother's occupation": { label: "مهنة الأم", hint: "رمز UCI — اختر من القائمة" },
    "Father's occupation": { label: "مهنة الأب", hint: "رمز UCI — اختر من القائمة" },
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
  shared: {
    noData: "لا بيانات متاحة من الخادم بعد.",
    dataTableAria: "جدول بيانات",
    costChart: {
      aria: "التكلفة لكل ألف طالب حسب نسبة تكلفة الخطأ السلبي إلى الخطأ الإيجابي",
      empty: "لا صفوف تكلفة متاحة من الخادم بعد.",
      axisX: "نسبة تكلفة FN:FP",
      axisY: "التكلفة لكل ألف طالب (FP = 1)",
      figcaption:
        "محور Y مكبّر حول النطاق المشاهد لتظهر الفروق الصغيرة؛ القيم الدقيقة في الجدول. التكاليف وحدات نسبية وليست نقودًا.",
      pointTitle: (model, ratio, value) => `${model} عند ${ratio}:1 — ${value}`,
    },
  },
  overview: {
    statsAria: "مؤشرات الدراسة الرئيسية",
    selectedModelLabel: "النموذج المختار (RQ3)",
    selectedSub: (size, fitSeconds) => `${size} معاملًا · زمن تدريب ${fitSeconds} ثانية`,
    costAwareRule: "قاعدة الانحراف المعياري الواحد المراعية للتكلفة",
    cvLabel: "‏CV macro-F1",
    cvSub: "تحقق متقاطع طبقي مكرر 3×5، تدريب فقط",
    testLabel: "‏Test macro-F1",
    testSub: "طلاب اختبار محجوبون · حد 50%",
    predictorLabel: "أداة التقدير",
    checking: "جارٍ التحقق…",
    ready: "جاهز",
    unavailable: "غير متاح",
    predictorReadySub: "نموذج التقدير متاح على هذا الخادم",
    predictorUnavailableSub: "نموذج التقدير غير متاح على هذا الخادم",
    summaryUnavailableTitle: "الملخص غير متاح",
    summaryUnavailableHint:
      "تحتاج الصفحة إلى الخادم لبيانات الملخص والعدالة. شغّل الخادم ثم حاول مرة أخرى.",
    findingsEyebrow: "أسئلة البحث",
    findingsTitle: "ما توصلت إليه الدراسة",
    findingsDescription: "أربع نتائج من المرحلتين 2–3، كل منها مرتبط بجدول تقارير يمكنك فحصه.",
    findings: [
      {
        tag: "RQ1",
        title: "إزالة القيم الشاذة غير ضرورية",
        body: "تبقى إزالة Isolation Forest وPCA + DBSCAN ضمن ضوضاء الطيات (Δ macro-F1 ≤ 0.001). علّم الصفوف المعرضة للخطر ولا تحذفها افتراضيًا.",
      },
      {
        tag: "RQ2",
        title: "ينخفض النقل بين المجموعات، فلا دمج",
        body: "‏macro-F1 عبر المجموعات 0.802 (UCI ← OULAD) و0.770 (OULAD ← UCI)، مقابل 0.824 / 0.815 داخل كل مجموعة. قُيِّم عبر المجموعات ولم يُدمج أبدًا.",
      },
      {
        tag: "RQ3",
        title: "التعقيد لا يحقق مكسبًا واضحًا",
        body: "أرخص نموذج مؤهل — Logistic Regression — يفوز بقاعدة الانحراف المعياري الواحد. تظهر حدود التكلفة في تبويب الأداء.",
      },
      {
        tag: "RQ4 / RQ5",
        title: "التفسيرات مستقرة وليست سببية",
        body: "تهيمن الوحدات المنجزة في الفصل الأول على ترتيب SHAP عبر بذور إعادة التدريب. التفسيرات تدعو لمراجعة بشرية؛ لا تثبت سبب التسرب.",
      },
    ],
    fairnessEyebrow: "فحص العدالة",
    fairnessTitle: "استرجاع الفئات الفرعية غير متجانس",
    fairnessDescription:
      "جاءت درجة كل طالب في التدريب من نموذج لم يتدرب على ذلك الطالب، بحد 50%. فحص فقط — ليست شهادة عدالة.",
    scholarshipFlag: "فجوة المنح مُعلَّمة",
    calloutLabel: "اكتشاف المنقطعين · الحاصلون على منح",
    calloutVs: (pct) => `مقابل ${pct} لغير الحاصلين على منح`,
    calloutBody:
      "يفوّت النموذج منقطعين حاصلين على منح أكثر عند حد 50%. هذه نتيجة فحص من اختبار الطلاب التدريبي أعلاه؛ لا تبرر حدودًا مختلفة لفئات مختلفة ولا أي إجراء آلي.",
    fairnessCaption: "الدقة والاسترجاع للتسرب حسب الفئة الفرعية (فحص الطلاب التدريبي، حد 50%)",
    fairnessColumns: {
      attribute: "السمة",
      group: "الفئة",
      n: "ن",
      prevalence: "الانتشار",
      precision: "الدقة Precision",
      recall: "الاسترجاع Recall",
    },
    tableNote:
      "تُعرض قيم الفئات كما هي مخزنة في UCI #697؛ لا تعيد هذه التجربة تعريف معناها. يكتم مشغّل العدالة الفئات أقل من 30 صفًا أو ذات فئة واحدة. لا يُسمَّى ترميز الجنس عمدًا.",
    caveatTitle: "النطاق.",
    caveatBody:
      "Basira نموذج بحثي أولي موجّه للإنتاج. الدرجات مخرجات نموذج ارتباطية عند نقطة تنبؤ نهاية الفصل الأول — ليست تأثيرات سببية ولا شهادة عدالة ولا قرارات آلية بشأن الطلاب.",
  },
  performance: {
    jumpAria: "أقسام الأداء",
    jumpMetrics: "مقاييس الاختبار",
    jumpCost: "حدود التكلفة",
    jumpRq1: "قيم RQ1 الشاذة",
    jumpRq2: "نقل RQ2 بين المجموعات",
    errorTitle: "تعذر تحميل بعض جداول الأداء",
    errorHint:
      "تُحمَّل الأقسام مستقلة، لذا أي جدول أعلاه ببيانات محدّث. أعد محاولة الصفحة أو راجع سجلات الخادم للنقطة الفاشلة.",
    metricsEyebrow: "المجموعة المحجوبة",
    metricsTitle: "مقاييس الاختبار",
    metricsDescription:
      "تقييم واحد لكل نموذج على مجموعة اختبار المرحلة 2. تتداخل فترات ثقة Bootstrap، لذا لا تستطيع هذه المجموعة ترتيب النماذج حسمًا.",
    metricsCaption: "مقاييس اختبار المرحلة 2 (حد 0.5)",
    columns: {
      model: "النموذج",
      macroF1CI: "‏Macro-F1 (فاصل ثقة 95%)",
      prAucCI: "‏PR-AUC (فاصل ثقة 95%)",
      rocAuc: "‏ROC-AUC",
      dropoutRecall: "استرجاع المنقطعين",
      fitS: "التدريب (ث)",
      cvMacroF1: "‏CV macro-F1",
      cvStd: "انحراف CV",
      parameters: "المعاملات",
      cost11: "التكلفة 1:1",
      cost101: "التكلفة 10:1",
      rule: "القاعدة",
      fnfp: "‏FN:FP",
      costPer1000: "التكلفة / 1000",
      policy: "السياسة",
      std: "الانحراف",
      removed: "أُزيل",
      scenario: "السيناريو",
      train: "التدريب",
      test: "الاختبار",
      macroF1: "‏Macro-F1",
      prAuc: "‏PR-AUC",
    },
    selectedChip: "المختار",
    costTitle: "حدود التكلفة",
    costDescription:
      "التكلفة النسبية لكل ألف طالب لكل افتراض تكلفة خطأ سلبي : خطأ إيجابي (FP = 1). نقطة التقاطع هي الجزء ذو الصلة بالقرار.",
    frontierCaption: "جدول الاختيار المراعي للتكلفة (متغيرات الأساس)",
    costNote:
      "الأرخص يعتمد على الافتراض: Random Forest عند 1:1، وLogistic Regression عند ≥3:1. التكاليف وحدات نسبية وليست نقودًا. الصف المختار هو أرخص نموذج ضمن انحراف معياري واحد من أفضل CV macro-F1.",
    showAllRatios: "أظهر كل نسب FN:FP",
    costTableCaption: "التكلفة لكل ألف طالب لكل نسبة ونموذج أساس",
    rq1Title: "هل تساعد إزالة القيم الشاذة؟",
    rq1Description:
      "‏CV macro-F1 المكرر دون إزالة ومع Isolation Forest وPCA + DBSCAN. تُدرَّب الكاشفات داخل كل طية تدريب.",
    rq1Note:
      "تبقى كل سياسة ضمن ضوضاء الطيات (Δ macro-F1 ≤ 0.001). الاستنتاج الصادق: «لا تحسن مقاسًا من الإزالة»؛ تعليم الصفوف المعرضة للخطر هو الافتراضي الأسلم.",
    rq2Title: "هل ينتقل النموذج عبر المجموعات؟",
    rq2Description:
      "خمس سمات متناسقة فقط؛ تُدرَّب المعالجة المسبقة على مجموعة المصدر التدريبية. لم تُدمج UCI وOULAD أبدًا.",
    rq2Caption: "النقل داخل المجموعة مقابل عبر المجموعات (الهدف الأساسي)",
    rq2NoteBefore:
      "ينخفض النقل باعتدال (macro-F1 ‏0.802 من UCI إلى OULAD، و0.770 من OULAD إلى UCI). صفوف الحساسية تغيّر معالجة تسمية OULAD ل",
    rq2NoteAfter: "؛ اقرأها كفحص متانة لا نتيجة رئيسية ثانية.",
    caveatTitle: "كيف تقرأ هذا التبويب.",
    caveatBody:
      "مقاييس الاختبار تقييم واحد على مجموعة محجوبة، لا مسابقة ترتيب. استقرار CV وافتراض التكلفة مقارنة أسلم. لا رقم هنا تأثير سببي.",
    detectors: {
      none: "دون إزالة",
      isolation_forest: "Isolation Forest",
      pca_dbscan: "PCA + DBSCAN",
    },
    scenarioText: (source, target, sensitivity) =>
      `من ${source.toUpperCase()} إلى ${target.toUpperCase()}${sensitivity ? " (حساسية)" : ""}`,
  },
  explanations: {
    errorTitle: "تعذر تحميل بعض بيانات التفسير",
    errorHint:
      "تُحمَّل الأقسام مستقلة، لذا قد يكون الاستقرار والحالات المحلية محدّثة. أعد المحاولة أو راجع سجلات الخادم.",
    globalEyebrow: "‏RQ4 · عام",
    globalTitle: "ما الذي يحرك النموذج إجمالًا؟",
    globalDescription:
      "متوسط |SHAP| لكل سمة أصلية (تُجمع أعمدة one-hot موقعة لكل طالب ثم تُوسط). تُقارن المقادير داخل نموذج لا عبر عائلات النماذج.",
    modelSelectLabel: "النموذج",
    emptyGlobal: "بيانات الأهمية العامة غير متاحة. استخدم إعادة المحاولة أعلاه.",
    topNote:
      "أفضل 12 سمة بمتوسط |SHAP|. تهيمن الوحدات المنجزة في الفصل الأول؛ هذه خاصية للنموذج الملائم عند نقطة التنبؤ هذه لا ادعاء سببي.",
    stabilityEyebrow: "‏RQ4 · استقرار",
    stabilityTitle: "هل تصمد الترتيبات عند إعادة التدريب؟",
    stabilityDescription:
      "ارتباط Spearman لترتيبات السمات العامة بين بذرتي إعادة تدريب. القيم قرب 1 تعني استقرار التفسير عبر الإعادات.",
    stabilityCaption: "استقرار الترتيب عبر بذور إعادة التدريب",
    columns: {
      model: "النموذج",
      seedA: "البذرة أ",
      seedB: "البذرة ب",
      spearman: "ارتباط رتب Spearman",
    },
    localEyebrow: "‏RQ5 · محلي",
    localTitle: "لماذا حصلت هذه الحالة على درجتها؟",
    localDescription:
      "مساهمات SHAP موقعة لحالات اختبار توضيحية مختارة بمعايير ثابتة. الأشرطة الموجبة ترفع درجة التسرب والسالبة تخفضها.",
    caseSelectLabel: "الحالة",
    noCases: "لا حالات محلية متاحة من الخادم بعد.",
    testRow: (position) => `صف الاختبار ${position}`,
    pushesUp: "ترفع تقدير التسرب",
    pushesDown: "تخفض تقدير التسرب",
    casesNote:
      "الحالات حكايات متطرفة مختارة بمعايير ثابتة — ليست عينة ممثلة ولا دليلًا على أن تغيير سمة يغيّر النتيجة.",
    caveatTitle: "‏SHAP ليست سببية.",
    caveatBody:
      "تصف التفسيرات النموذج الملائم لا عملية التسرب. تتقاسم متغيرات الفصل الأول المترابطة الفضل عبر النماذج، ولا يجوز استخدام سمات حساسة أو بديلة لتبرير معاملة مختلفة أبدًا.",
    caseCategories: {
      highest_risk: "أعلى مخاطر",
      borderline_risk: "مخاطر حدّية",
      lowest_risk: "أدنى مخاطر",
    },
  },
};

export const translations: Record<Lang, Dict> = { en, ar };

export function dirOf(lang: Lang): Dir {
  return lang === "ar" ? "rtl" : "ltr";
}
