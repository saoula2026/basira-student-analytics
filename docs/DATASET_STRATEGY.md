# Dataset Strategy

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 5), split during Phase 0 on 2026-12-12. Verify licenses and current versions before use.

## 5.1 Candidate datasets (verify licenses and current versions before use)
| Dataset | Domain | Notes |
|---|---|---|
| UCI Student Performance | Secondary school, grades | Predicts grades, not dropout; different target |
| UCI Predict Students' Dropout and Academic Success | Higher education, dropout | Best candidate for primary dataset |
| Open University Learning Analytics (OULAD) | Online learning, VLE clicks | Very different structure (relational, behavioral logs) |
| Kaggle engagement/dropout sets | Varies | Check provenance and quality first |

## 5.2 Recommended approach
1. **Primary dataset:** choose one strong dataset with a real dropout/outcome target.
2. Build the full pipeline on it alone first.
3. **Secondary dataset:** only as a separate experiment (RQ2).
4. Merge only if the mapping is defensible. Otherwise do **cross-dataset evaluation** (train on A, test on B) instead of merging. That is often more honest and still gives research value.

## 5.3 Merge protocol (all steps required)
1. **Compatibility check:** same domain, comparable feature semantics, target definition unifiable.
2. **Mapping table** (`docs/DATASET_STRATEGY.md`):

| Dataset A | Dataset B | Unified name | Transform | Notes |
|---|---|---|---|---|
| age | Age | age | none | |
| attendance | attendance_rate | attendance | % → 0–1 | |
| grade | final_score | performance | rescale to 0–1 | different grading systems |
| dropout | status | target | map to binary | document class mapping |

3. **Unify units and definitions** (percent vs fraction, grading scales, status labels).
4. **Add `source_dataset` column.** Use it for analysis, but do not let the model use it as a shortcut feature in the final model (test both ways and report).
5. **Distribution shift check:** per-feature KS test / PSI, plus a domain classifier (can a model tell A from B? AUC near 0.5 = good).
6. **Evaluate:** before merge vs after merge, and cross-dataset tests.
7. **Document** every decision in DECISIONS.md.

## 5.4 Red flags (stop and ask)
- Different target meaning (e.g., grade prediction vs dropout).
- Different populations with no overlapping features beyond 3–4 columns.
- Merge improves metrics only because `source_dataset` leaks the label.
- Sensitive attributes (gender, nationality, etc.): handle under the ethics section, do not silently drop or silently use.

---

## 5.5 Phase 1 selection (2026-12-12)

**Selected primary dataset:** UCI #697, *Predict Students' Dropout and Academic Success*.

| Field | Value |
|---|---|
| Creators | Realinho, Vieira Martins, Machado, Baptista (2021) |
| Repository / DOI | <https://archive.ics.uci.edu/dataset/697> / 10.24432/C5MC89 |
| License | **CC BY 4.0** (verified on the UCI page and DOI record, 2026-12-12) |
| Shape | 4,424 rows x 36 columns, no missing values |
| Target counts | Dropout 1,421; Enrolled 794; Graduate 2,209 |
| Primary binary target | Dropout (1) vs Graduate (0), n=3,630; `Enrolled` excluded (D-009) |
| Raw checksum | SHA-256 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae` |
| Loader | `basira.data.load_uci697_dropout` (normalizes `;`, BOM, stray header tab) |

Reporting rules: the 3-class view and a sensitivity run counting `Enrolled` as non-dropout are
reported alongside the primary binary results. The exclusion must be disclosed in every result
table.

**Secondary dataset (shortlist):** OULAD, CC BY 4.0, DOI 10.1038/sdata.2017.171, relational
VLE/assessment tables. Different structure and target semantics (`final_result`); use for
**cross-dataset evaluation only**, never merged (D-004). Mapping draft: T-104.

**Rejected:** UCI #320 (grade prediction, not dropout), Kaggle engagement/dropout sets
(unstable provenance/licenses).

**Data governance:** raw files live in `data/raw/` (gitignored); provenance and checksums are
recorded here. Attribution is required by CC BY 4.0 in reports and any redistribution.
