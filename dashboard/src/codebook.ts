/**
 * Verified UCI #697 categorical code labels for dashboard dropdowns.
 *
 * Source: official UCI Machine Learning Repository metadata for dataset
 * #697 (DOI 10.24432/C5MC89), variables API
 * `archive.ics.uci.edu/api/dataset?id=697`, cross-checked against the
 * codes actually present in the repository's local
 * `data/raw/uci_697/data.csv` (4,424 rows). Observed codes are offered
 * (Application order keeps the full documented 0–9 scale); every English
 * label below is the codebook wording (lightly
 * shortened only where the codebook itself uses a short form), and the
 * Arabic label is its semantic translation. Submissions always send the
 * exact integer `value`. AdditionalInfo: Gender is documented there as
 * `1 – male, 0 – female`; Application order as `0 – first choice` …
 * `9 – last choice`.
 */

export interface CodeOption {
  value: number;
  en: string;
  ar: string;
}

const YES_NO: CodeOption[] = [
  { value: 1, en: "Yes (1)", ar: "نعم (1)" },
  { value: 0, en: "No (0)", ar: "لا (0)" },
];

const ATTENDANCE: CodeOption[] = [
  { value: 1, en: "Daytime (1)", ar: "نهاري (1)" },
  { value: 0, en: "Evening (0)", ar: "مسائي (0)" },
];

const GENDER: CodeOption[] = [
  { value: 1, en: "Male (1)", ar: "ذكر (1)" },
  { value: 0, en: "Female (0)", ar: "أنثى (0)" },
];

const MARITAL: CodeOption[] = [
  { value: 1, en: "Single (1)", ar: "أعزب (1)" },
  { value: 2, en: "Married (2)", ar: "متزوج (2)" },
  { value: 3, en: "Widower (3)", ar: "أرمل (3)" },
  { value: 4, en: "Divorced (4)", ar: "مطلق (4)" },
  { value: 5, en: "Facto union (5)", ar: "اتحاد فعلي (5)" },
  { value: 6, en: "Legally separated (6)", ar: "منفصل قانونيًا (6)" },
];

const APPLICATION_ORDER: CodeOption[] = [
  { value: 0, en: "0 — first choice", ar: "0 — الخيار الأول" },
  { value: 1, en: "1 — choice", ar: "1 — اختيار" },
  { value: 2, en: "2 — choice", ar: "2 — اختيار" },
  { value: 3, en: "3 — choice", ar: "3 — اختيار" },
  { value: 4, en: "4 — choice", ar: "4 — اختيار" },
  { value: 5, en: "5 — choice", ar: "5 — اختيار" },
  { value: 6, en: "6 — choice", ar: "6 — اختيار" },
  { value: 7, en: "7 — choice", ar: "7 — اختيار" },
  { value: 8, en: "8 — choice", ar: "8 — اختيار" },
  { value: 9, en: "9 — last choice", ar: "9 — الخيار الأخير" },
];

const APPLICATION_MODE: CodeOption[] = [
  { value: 1, en: "1st phase – general contingent (1)", ar: "المرحلة الأولى – المسار العام (1)" },
  { value: 2, en: "Ordinance No. 612/93 (2)", ar: "الأمر رقم 612/93 (2)" },
  { value: 5, en: "1st phase – special contingent, Azores (5)", ar: "المرحلة الأولى – مسار خاص، الأزور (5)" },
  { value: 7, en: "Holders of other higher courses (7)", ar: "حاملو مؤهلات عليا أخرى (7)" },
  { value: 10, en: "Ordinance No. 854-B/99 (10)", ar: "الأمر رقم 854-B/99 (10)" },
  { value: 15, en: "International student, bachelor (15)", ar: "طالب دولي، بكالوريوس (15)" },
  { value: 16, en: "1st phase – special contingent, Madeira (16)", ar: "المرحلة الأولى – مسار خاص، ماديرا (16)" },
  { value: 17, en: "2nd phase – general contingent (17)", ar: "المرحلة الثانية – المسار العام (17)" },
  { value: 18, en: "3rd phase – general contingent (18)", ar: "المرحلة الثالثة – المسار العام (18)" },
  { value: 26, en: "Ordinance No. 533-A/99 b2, different plan (26)", ar: "الأمر 533-A/99 ب2، خطة مختلفة (26)" },
  { value: 27, en: "Ordinance No. 533-A/99 b3, other institution (27)", ar: "الأمر 533-A/99 ب3، مؤسسة أخرى (27)" },
  { value: 39, en: "Over 23 years old (39)", ar: "فوق 23 سنة (39)" },
  { value: 42, en: "Transfer (42)", ar: "تحويل (42)" },
  { value: 43, en: "Change of course (43)", ar: "تغيير البرنامج (43)" },
  { value: 44, en: "Technological specialization diploma holders (44)", ar: "حاملو دبلوم تخصص تقني (44)" },
  { value: 51, en: "Change of institution/course (51)", ar: "تغيير المؤسسة/البرنامج (51)" },
  { value: 53, en: "Short cycle diploma holders (53)", ar: "حاملو دبلوم قصير الدورة (53)" },
  { value: 57, en: "Change of institution/course, international (57)", ar: "تغيير المؤسسة/البرنامج، دولي (57)" },
];

const COURSE: CodeOption[] = [
  { value: 33, en: "Biofuel Production Technologies (33)", ar: "تقنيات إنتاج الوقود الحيوي (33)" },
  { value: 171, en: "Animation and Multimedia Design (171)", ar: "تصميم الرسوم المتحركة والوسائط المتعددة (171)" },
  { value: 8014, en: "Social Service, evening attendance (8014)", ar: "الخدمة الاجتماعية، مسائي (8014)" },
  { value: 9003, en: "Agronomy (9003)", ar: "علم الزراعة (9003)" },
  { value: 9070, en: "Communication Design (9070)", ar: "تصميم الاتصالات (9070)" },
  { value: 9085, en: "Veterinary Nursing (9085)", ar: "التمريض البيطري (9085)" },
  { value: 9119, en: "Informatics Engineering (9119)", ar: "هندسة المعلوماتية (9119)" },
  { value: 9130, en: "Equinculture (9130)", ar: "تربية الخيول (9130)" },
  { value: 9147, en: "Management (9147)", ar: "إدارة الأعمال (9147)" },
  { value: 9238, en: "Social Service (9238)", ar: "الخدمة الاجتماعية (9238)" },
  { value: 9254, en: "Tourism (9254)", ar: "السياحة (9254)" },
  { value: 9500, en: "Nursing (9500)", ar: "التمريض (9500)" },
  { value: 9556, en: "Oral Hygiene (9556)", ar: "صحة الفم (9556)" },
  { value: 9670, en: "Advertising and Marketing Management (9670)", ar: "إدارة الإعلان والتسويق (9670)" },
  { value: 9773, en: "Journalism and Communication (9773)", ar: "الصحافة والاتصال (9773)" },
  { value: 9853, en: "Basic Education (9853)", ar: "التعليم الأساسي (9853)" },
  { value: 9991, en: "Management, evening attendance (9991)", ar: "إدارة الأعمال، مسائي (9991)" },
];

const NATIONALITY: CodeOption[] = [
  { value: 1, en: "Portuguese (1)", ar: "برتغالي (1)" },
  { value: 2, en: "German (2)", ar: "ألماني (2)" },
  { value: 6, en: "Spanish (6)", ar: "إسباني (6)" },
  { value: 11, en: "Italian (11)", ar: "إيطالي (11)" },
  { value: 13, en: "Dutch (13)", ar: "هولندي (13)" },
  { value: 14, en: "English (14)", ar: "إنجليزي (14)" },
  { value: 17, en: "Lithuanian (17)", ar: "ليتواني (17)" },
  { value: 21, en: "Angolan (21)", ar: "أنغولي (21)" },
  { value: 22, en: "Cape Verdean (22)", ar: "من كابو فيردي (22)" },
  { value: 24, en: "Guinean (24)", ar: "غيني (24)" },
  { value: 25, en: "Mozambican (25)", ar: "موزمبيقي (25)" },
  { value: 26, en: "Santomean (26)", ar: "من ساو تومي (26)" },
  { value: 32, en: "Turkish (32)", ar: "تركي (32)" },
  { value: 41, en: "Brazilian (41)", ar: "برازيلي (41)" },
  { value: 62, en: "Romanian (62)", ar: "روماني (62)" },
  { value: 100, en: "Moldovan (100)", ar: "مولدوفي (100)" },
  { value: 101, en: "Mexican (101)", ar: "مكسيكي (101)" },
  { value: 103, en: "Ukrainian (103)", ar: "أوكراني (103)" },
  { value: 105, en: "Russian (105)", ar: "روسي (105)" },
  { value: 108, en: "Cuban (108)", ar: "كوبي (108)" },
  { value: 109, en: "Colombian (109)", ar: "كولومبي (109)" },
];

/** Shared education-level wording (codebook); fields use observed subsets. */
const QUALIFICATIONS: Record<number, CodeOption> = {
  1: { value: 1, en: "Secondary education – 12th year or equiv. (1)", ar: "تعليم ثانوي – السنة 12 أو ما يعادلها (1)" },
  2: { value: 2, en: "Higher education – bachelor's degree (2)", ar: "تعليم عالٍ – بكالوريوس (2)" },
  3: { value: 3, en: "Higher education – degree (3)", ar: "تعليم عالٍ – درجة جامعية (3)" },
  4: { value: 4, en: "Higher education – master's (4)", ar: "تعليم عالٍ – ماجستير (4)" },
  5: { value: 5, en: "Higher education – doctorate (5)", ar: "تعليم عالٍ – دكتوراه (5)" },
  6: { value: 6, en: "Frequency of higher education (6)", ar: "التحاق بالتعليم العالي (6)" },
  9: { value: 9, en: "12th year of schooling – not completed (9)", ar: "السنة 12 غير مكتملة (9)" },
  10: { value: 10, en: "11th year of schooling – not completed (10)", ar: "السنة 11 غير مكتملة (10)" },
  11: { value: 11, en: "7th year, old system (11)", ar: "السنة 7، النظام القديم (11)" },
  12: { value: 12, en: "Other – 11th year of schooling (12)", ar: "أخرى – السنة 11 (12)" },
  14: { value: 14, en: "10th year of schooling (14)", ar: "السنة 10 (14)" },
  15: { value: 15, en: "10th year of schooling – not completed (15)", ar: "السنة 10 غير مكتملة (15)" },
  18: { value: 18, en: "General commerce course (18)", ar: "دورة تجارة عامة (18)" },
  19: { value: 19, en: "Basic education 3rd cycle, 9th–11th year or equiv. (19)", ar: "تعليم أساسي، الدورة 3 (9–11) أو ما يعادلها (19)" },
  22: { value: 22, en: "Technical-professional course (22)", ar: "دورة تقنية مهنية (22)" },
  26: { value: 26, en: "7th year of schooling (26)", ar: "السنة 7 (26)" },
  27: { value: 27, en: "2nd cycle of general high school course (27)", ar: "الدورة الثانية من الثانوية العامة (27)" },
  29: { value: 29, en: "9th year of schooling – not completed (29)", ar: "السنة 9 غير مكتملة (29)" },
  30: { value: 30, en: "8th year of schooling (30)", ar: "السنة 8 (30)" },
  34: { value: 34, en: "Unknown (34)", ar: "غير معروف (34)" },
  35: { value: 35, en: "Can't read or write (35)", ar: "لا يقرأ ولا يكتب (35)" },
  36: { value: 36, en: "Can read without a 4th year of schooling (36)", ar: "يقرأ دون إكمال 4 سنوات دراسية (36)" },
  37: { value: 37, en: "Basic education 1st cycle, 4th–5th year or equiv. (37)", ar: "تعليم أساسي، الدورة 1 (4–5) أو ما يعادلها (37)" },
  38: { value: 38, en: "Basic education 2nd cycle, 6th–8th year or equiv. (38)", ar: "تعليم أساسي، الدورة 2 (6–8) أو ما يعادلها (38)" },
  39: { value: 39, en: "Technological specialization course (39)", ar: "دورة تخصص تقني (39)" },
  40: { value: 40, en: "Higher education – degree, 1st cycle (40)", ar: "تعليم عالٍ – درجة، الدورة 1 (40)" },
  41: { value: 41, en: "Specialized higher studies course (41)", ar: "دراسات عليا متخصصة (41)" },
  42: { value: 42, en: "Professional higher technical course (42)", ar: "دورة تقنية مهنية عليا (42)" },
  43: { value: 43, en: "Higher education – master, 2nd cycle (43)", ar: "تعليم عالٍ – ماجستير، الدورة 2 (43)" },
  44: { value: 44, en: "Higher education – doctorate, 3rd cycle (44)", ar: "تعليم عالٍ – دكتوراه، الدورة 3 (44)" },
};

const FATHER_QUALIFICATION_EXTRA: CodeOption[] = [
  { value: 13, en: "2nd year complementary high school course (13)", ar: "السنة الثانية – دورة ثانوية تكميلية (13)" },
  { value: 20, en: "Complementary high school course (20)", ar: "دورة ثانوية تكميلية (20)" },
  { value: 25, en: "Complementary high school course – not concluded (25)", ar: "دورة ثانوية تكميلية غير مكتملة (25)" },
  { value: 31, en: "General course of administration and commerce (31)", ar: "دورة عامة في الإدارة والتجارة (31)" },
  { value: 33, en: "Supplementary accounting and administration (33)", ar: "محاسبة وإدارة تكميلية (33)" },
];

function pick(codes: number[]): CodeOption[] {
  return codes.map((code) => QUALIFICATIONS[code]).filter(Boolean);
}

const PREVIOUS_QUALIFICATION: CodeOption[] = pick([1, 2, 3, 4, 5, 6, 9, 10, 12, 14, 15, 19, 38, 39, 40, 42, 43]);
const MOTHER_QUALIFICATION: CodeOption[] = pick([
  1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 18, 19, 22, 26, 27, 29, 30, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
]);
const FATHER_QUALIFICATION: CodeOption[] = [
  ...pick([1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 18, 19, 22, 26, 27, 29, 30, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]),
  ...FATHER_QUALIFICATION_EXTRA,
].sort((a, b) => a.value - b.value);

const OCCUPATION_BASE: Record<number, CodeOption> = {
  0: { value: 0, en: "Student (0)", ar: "طالب (0)" },
  1: { value: 1, en: "Legislative/executive representatives, directors and executive managers (1)", ar: "قيادات تشريعية/تنفيذية ومدراء (1)" },
  2: { value: 2, en: "Specialists in intellectual and scientific activities (2)", ar: "أخصائيون علميون وفكريون (2)" },
  3: { value: 3, en: "Intermediate level technicians and professions (3)", ar: "فنيون ومهنيون متوسطون (3)" },
  4: { value: 4, en: "Administrative staff (4)", ar: "موظفو إداريون (4)" },
  5: { value: 5, en: "Personal services, security/safety workers and sellers (5)", ar: "خدمات شخصية وأمن وباعة (5)" },
  6: { value: 6, en: "Farmers and skilled workers in agriculture, fisheries and forestry (6)", ar: "مزارعون وعمال ماهرون في الزراعة والصيد والغابات (6)" },
  7: { value: 7, en: "Skilled workers in industry, construction and craftsmen (7)", ar: "عمال ماهرون في الصناعة والبناء والحرف (7)" },
  8: { value: 8, en: "Installation and machine operators and assemblers (8)", ar: "مشغلو آلات ومجمّعون (8)" },
  9: { value: 9, en: "Unskilled workers (9)", ar: "عمال غير ماهرين (9)" },
  10: { value: 10, en: "Armed forces professions (10)", ar: "مهن القوات المسلحة (10)" },
  90: { value: 90, en: "Other situation (90)", ar: "حالة أخرى (90)" },
  99: { value: 99, en: "Blank in source data (99)", ar: "فارغ في البيانات المصدر (99)" },
};

const OCCUPATION_DETAIL: Record<number, CodeOption> = {
  101: { value: 101, en: "Armed forces officers (101)", ar: "ضباط القوات المسلحة (101)" },
  102: { value: 102, en: "Armed forces sergeants (102)", ar: "رتباء القوات المسلحة (102)" },
  103: { value: 103, en: "Other armed forces personnel (103)", ar: "أفراد آخرون في القوات المسلحة (103)" },
  112: { value: 112, en: "Directors of administrative and commercial services (112)", ar: "مديرو خدمات إدارية وتجارية (112)" },
  114: { value: 114, en: "Hotel, catering, trade and other services directors (114)", ar: "مديرو فنادق وضيافة وتجارة وخدمات (114)" },
  121: { value: 121, en: "Specialists in physical sciences, mathematics, engineering and related techniques (121)", ar: "أخصائيو علوم طبيعية ورياضيات وهندسة (121)" },
  122: { value: 122, en: "Health professionals (122)", ar: "مهنيون صحيون (122)" },
  123: { value: 123, en: "Teachers (123)", ar: "معلمون (123)" },
  124: { value: 124, en: "Finance, accounting and administrative organization specialists (124)", ar: "أخصائيو مالية ومحاسبة وتنظيم إداري (124)" },
  125: { value: 125, en: "ICT specialists (125)", ar: "أخصائيو تقنية المعلومات والاتصالات (125)" },
  131: { value: 131, en: "Intermediate science/engineering technicians (131)", ar: "فنيون علوم وهندسة متوسطون (131)" },
  161: { value: 161, en: "Market-oriented farmers and skilled agricultural/animal production workers (161)", ar: "مزارعون موجهون للسوق وعمال زراعة وحيوان ماهرون (161)" },
  173: { value: 173, en: "Skilled workers in printing, precision instruments, jewelers and artisans (173)", ar: "عمال طباعة وأدوات دقيقة وصياغة وحرفيون ماهرون (173)" },
  132: { value: 132, en: "Intermediate health technicians/professionals (132)", ar: "فنيون صحيون متخصصون (132)" },
  134: { value: 134, en: "Intermediate legal/social/sports/cultural technicians (134)", ar: "فنيون قانونيون واجتماعيون ورياضيون وثقافيون (134)" },
  135: { value: 135, en: "ICT technicians (135)", ar: "فنيو تقنية المعلومات والاتصالات (135)" },
  141: { value: 141, en: "Office workers, secretaries and data-processing operators (141)", ar: "موظفو مكاتب وسكرتيرون ومشغلو بيانات (141)" },
  143: { value: 143, en: "Data, accounting, statistical and financial operators (143)", ar: "مشغلو بيانات ومحاسبة وإحصاء ومالية (143)" },
  144: { value: 144, en: "Other administrative support staff (144)", ar: "موظفو دعم إداري آخرون (144)" },
  151: { value: 151, en: "Personal service workers (151)", ar: "عمال خدمات شخصية (151)" },
  152: { value: 152, en: "Sellers (152)", ar: "باعة (152)" },
  153: { value: 153, en: "Personal care workers and the like (153)", ar: "عمال رعاية شخصية ونحوهم (153)" },
  154: { value: 154, en: "Protection and security services personnel (154)", ar: "أفراد حماية وأمن (154)" },
  163: { value: 163, en: "Subsistence farmers, livestock keepers, fishers, hunters (163)", ar: "مزارعو كفاف ومربو مواشي وصيادون (163)" },
  171: { value: 171, en: "Skilled construction workers except electricians (171)", ar: "عمال بناء ماهرون عدا الكهربائيين (171)" },
  172: { value: 172, en: "Skilled metallurgy/metalworking workers (172)", ar: "عمال معادن ماهرون (172)" },
  174: { value: 174, en: "Skilled electricity/electronics workers (174)", ar: "عمال كهرباء وإلكترونيات ماهرون (174)" },
  175: { value: 175, en: "Food processing, woodworking, clothing workers (175)", ar: "عمال تصنيع غذائي ونجارة وملابس (175)" },
  181: { value: 181, en: "Fixed plant and machine operators (181)", ar: "مشغلو مصانع ومعدات ثابتة (181)" },
  182: { value: 182, en: "Assembly workers (182)", ar: "عمال تجميع (182)" },
  183: { value: 183, en: "Vehicle drivers and mobile equipment operators (183)", ar: "سائقون ومشغلو معدات متحركة (183)" },
  191: { value: 191, en: "Cleaning workers (191)", ar: "عمال نظافة (191)" },
  192: { value: 192, en: "Unskilled agriculture/animal/fishery/forestry workers (192)", ar: "عمال غير ماهرين في الزراعة وتربية الحيوان والصيد والغابات (192)" },
  193: { value: 193, en: "Unskilled extractive/construction/manufacturing/transport workers (193)", ar: "عمال غير ماهرين في الاستخراج والبناء والتصنيع والنقل (193)" },
  194: { value: 194, en: "Meal preparation assistants (194)", ar: "مساعدو تحضير وجبات (194)" },
  195: { value: 195, en: "Street vendors except food, street service providers (195)", ar: "باعة شوارع عدا الطعام ومقدمو خدمات شوارع (195)" },
};

function occupations(codes: number[]): CodeOption[] {
  return codes
    .map((code) => OCCUPATION_BASE[code] ?? OCCUPATION_DETAIL[code])
    .filter(Boolean)
    .sort((a, b) => a.value - b.value);
}

const MOTHER_OCCUPATION: CodeOption[] = occupations([
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 122, 123, 125, 131, 132, 134, 141, 143, 144, 151, 152, 153, 171, 173, 175, 191, 192, 193, 194,
]);
const FATHER_OCCUPATION: CodeOption[] = occupations([
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 101, 102, 103, 112, 114, 121, 122, 123, 124, 131, 132, 134, 135, 141, 143, 144, 151, 152, 153, 154, 161, 163, 171, 172, 174, 175, 181, 182, 183, 192, 193, 194, 195,
]);

/** Dropdown options keyed by exact API feature name. */
export const UCI_CODE_OPTIONS: Record<string, CodeOption[]> = {
  "Marital status": MARITAL,
  Gender: GENDER,
  Nacionality: NATIONALITY,
  "Application mode": APPLICATION_MODE,
  "Application order": APPLICATION_ORDER,
  Course: COURSE,
  "Previous qualification": PREVIOUS_QUALIFICATION,
  "Mother's qualification": MOTHER_QUALIFICATION,
  "Father's qualification": FATHER_QUALIFICATION,
  "Mother's occupation": MOTHER_OCCUPATION,
  "Father's occupation": FATHER_OCCUPATION,
  International: YES_NO,
  Displaced: YES_NO,
  "Educational special needs": YES_NO,
  Debtor: YES_NO,
  "Tuition fees up to date": YES_NO,
  "Scholarship holder": YES_NO,
  "Daytime/evening attendance": ATTENDANCE,
};
