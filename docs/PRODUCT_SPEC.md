# Product Specification (API + Dashboard)

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 7), split during Phase 0 on 2026-12-12. Ethics and privacy requirements are detailed in `docs/ETHICS.md`.

## 7.1 API endpoints (MVP)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status |
| GET | `/models` | List models + metadata |
| GET | `/models/{id}/metrics` | Performance + cost info |
| POST | `/predict` | Risk score for one student (validated input) |
| POST | `/predict/batch` | Batch CSV scoring |
| POST | `/explain` | SHAP values for one student |
| GET | `/experiments` | Summary of research results |

Rules: Pydantic schemas, input validation with clear errors, no raw data stored, versioned model artifact loaded at startup.

## 7.2 Dashboard pages
1. **Overview:** project identity, key findings, dataset summary.
2. **Risk Explorer:** list/filter students by risk; drill into one student.
3. **SHAP Explorer:** global importance, local explanation, caveat banner.
4. **Model Performance:** metrics, calibration, performance-vs-cost frontier.
5. **Experiments:** results for RQ1–RQ5 (outliers, merge, simple vs complex).
6. **Methodology:** short explanation of the cost-aware philosophy.

## 7.3 UX principles
- Decision-support first: clear risk levels, reasons, suggested review (never automatic decisions about students).
- Plain language for non-technical staff.
- Show uncertainty and limitations visibly.
- Responsive, accessible, RTL-ready (Arabic option is a nice differentiator for the Algerian/Arab-world context).

## 7.4 Ethics & privacy
- Student data is sensitive: use public datasets only for the prototype.
- No automated high-stakes decisions: the tool supports human review.
- Document bias risks, subgroup performance, and intended-use limits in `docs/ETHICS.md`.

---
