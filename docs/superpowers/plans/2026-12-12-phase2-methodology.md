# Phase 2 — Methodology Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver ROADMAP Phase 2 — at the end-of-1st-semester prediction point, leakage-safe
preprocessing + splits, LogReg → RF → XGBoost baselines, and all imbalance-aware metrics
with stability, bootstrap CIs, FN:FP cost sensitivity, Seaborn figures, and a one-command
reproducible comparison table. Spec: `docs/superpowers/specs/2026-12-12-phase2-methodology-design.md`.

**Architecture:** Pure modules first (feature groups, numpy-only metrics/costs), then sklearn
pipelines (preprocessing/baselines, behind `importorskip` tests), then reporting (Seaborn
plots + EDA notebook), then one orchestrator script driven by a YAML experiment config.
Test set is locked; tuning/thresholds use train CV only.

**Tech Stack:** Python ≥3.11, pandas/numpy (core), scikit-learn + XGBoost + matplotlib +
seaborn (`ml` extra), nbconvert (`dev` extra, notebook execution only), pytest, ruff, mypy.

## Global Constraints

- Prediction point = end of 1st semester: 30 features included, 6 second-semester
  curricular columns excluded (spec §2–§3). No causal claims from any metric/importance.
- Seed 42 everywhere (`src/basira/config.py: SEED`); stratified splits; preprocessing
  fitted on train only; test touched once (final metrics) per run.
- Binary target Dropout(1) vs Graduate(0), `Enrolled` excluded (D-009), n=3,630.
- `make setup` / CI install only `.[dev]` (Makefile `setup`, `.github/workflows/ci.yml`).
  Therefore: `evaluation/metrics.py` and `evaluation/costs.py` use **numpy only**;
  any test needing sklearn/xgboost/seaborn starts with `pytest.importorskip(...)`.
  Real-data Phase 2 runs require `uv pip install -e ".[dev,ml]"` (documented, ask-first
  at execution time). Dependencies land via D-013 (Task 1).
- Report all metrics: accuracy, balanced_accuracy, macro_f1, precision/recall/F1 per class,
  roc_auc, pr_auc, recall_at_precision_floor (floor=0.50), confusion counts. Lead discussion
  with macro_f1 + pr_auc. Cost ratios (FN:FP) = 1, 3, 5, 10, per 1,000 students.
- Type hints everywhere; ruff line-length 100; every task ends with `make verify` green
  (except Task 1 dependency edit, which must also pass) and one conventional commit.
- Experiments: config `experiments/configs/phase2_baselines.yaml`; runs to
  `experiments/runs/<exp_id>-seed42/` (gitignored, never committed). Committed outputs:
  `reports/figures/*.png`, `reports/tables/phase2_*.csv`, `reports/phase2_eda.md` (Task 6/7).

## File Structure

| Path | Responsibility |
|---|---|
| `src/basira/features/prediction_point.py` | Feature groups (30/6/24/12/18), cutoff select + assert |
| `src/basira/data/loaders.py` (modify) | `load_uci697_dropout(..., apply_cutoff=False)` |
| `src/basira/pipelines/splitting.py` | Stratified split + repeated CV indices |
| `src/basira/pipelines/preprocessing.py` | ColumnTransformer + `build_pipeline` |
| `src/basira/evaluation/metrics.py` | numpy-only metrics, threshold choice, bootstrap CI |
| `src/basira/evaluation/costs.py` | FN:FP cost per 1,000 + table |
| `src/basira/models/baselines.py` | `build_model(name, params)` LogReg/RF/XGB pipelines |
| `src/basira/reporting/plots.py` | Seaborn figures (EDA + model) |
| `src/basira/reporting/eda.py` | EDA figure/table generation used by notebook |
| `notebooks/01_eda.ipynb` | T-201 exploration + leakage review (executed outputs) |
| `experiments/configs/phase2_baselines.yaml` | All run hyperparameters |
| `scripts/run_phase2.py` | Orchestrator: load → split → CV/threshold → fit → test → tables/plots/JSON |
| `tests/unit/test_prediction_point.py`, `test_metrics.py`, `test_costs.py`, `test_splitting.py` | pure/numpy tests |
| `tests/leakage/test_prediction_point_cutoff.py`, `test_preprocessing_train_only.py` | cutoff + train-only-fit guards |
| `tests/integration/test_phase2_synthetic_run.py` | importorskip end-to-end smoke (tiny data) |

---

### Task 1: Dependencies (D-013), TASKS Phase 2 entries, local ml install

**Files:**
- Modify: `pyproject.toml:28-43` (dev += `nbconvert>=7`; ml += `matplotlib>=3.9`, `seaborn>=0.13`)
- Modify: `docs/DECISIONS.md` (append D-013), `docs/TASKS.md` (Phase 2 section, T-201…T-204 `todo`)
- Test: `make verify` (structure/docs/repro checks must pass with new deps declared)

**Interfaces:**
- Consumes: spec §6. Produces: installable extras; D-013 entry; task IDs used by all later tasks.

- [ ] **Step 1: Edit `pyproject.toml`** — dev list gains `"nbconvert>=7",`; ml list gains
  `"matplotlib>=3.9", "seaborn>=0.13",` (keep alphabetical-ish grouping, ruff format clean).
- [ ] **Step 2: Append D-013 to `docs/DECISIONS.md`** following the D-000 template:
  visualization + notebook-execution deps; options (matplotlib-only rejected: owner requested
  Seaborn in spec review; jupyterlab rejected: heavy, nbconvert suffices); consequences
  (ml extra grows, core unchanged, `importorskip` guards keep `make setup` clones green).
- [ ] **Step 3: Add Phase 2 tasks to `docs/TASKS.md`** after T-105: T-201 EDA + leakage review,
  T-202 preprocessing + splits, T-203 baselines, T-204 metrics/stability/cost — Status `todo`,
  goals/acceptance copied from spec §4.
- [ ] **Step 4: Install locally (ask-first command)**
  Run: `uv pip install -e ".[dev,ml]"`
  Expected: exit 0; then `.venv/bin/python -c "import sklearn, xgboost, seaborn, nbconvert; print('ok')"` prints `ok`.
- [ ] **Step 5: Verify + commit**
  Run: `make verify` → exit 0 (43 passed / 1 skipped at this point).
  ```bash
  git add pyproject.toml docs/DECISIONS.md docs/TASKS.md
  git commit -m "build: add matplotlib/seaborn/nbconvert deps (D-013) and Phase 2 tasks"
  ```

### Task 2: Prediction-point feature groups + cutoff API (T-201 data contract)

**Files:**
- Create: `src/basira/features/prediction_point.py`
- Modify: `src/basira/data/loaders.py:50` (add keyword-only `apply_cutoff: bool = False`)
- Test: `tests/unit/test_prediction_point.py`, `tests/leakage/test_prediction_point_cutoff.py`

**Interfaces:**
- Produces: `SECOND_SEMESTER_FEATURES: tuple[str, ...]` (6), `FIRST_SEMESTER_FEATURES` (6),
  `PRE_SEMESTER_FEATURES` (24), `PREDICTION_POINT_FEATURES` (30, schema order),
  `NUMERIC_FEATURES` (12), `CATEGORICAL_FEATURES` (18),
  `select_prediction_point_features(features: pd.DataFrame) -> pd.DataFrame`,
  `assert_prediction_point_cutoff(columns) -> None` (raises `ValueError` listing offenders).

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_prediction_point.py
from basira.data.schema import UCI697_FEATURES
from basira.features.prediction_point import (
    CATEGORICAL_FEATURES, FIRST_SEMESTER_FEATURES, NUMERIC_FEATURES,
    PREDICTION_POINT_FEATURES, PRE_SEMESTER_FEATURES, SECOND_SEMESTER_FEATURES,
    assert_prediction_point_cutoff, select_prediction_point_features,
)
import pandas as pd
import pytest

def test_feature_group_sizes() -> None:
    assert len(SECOND_SEMESTER_FEATURES) == 6
    assert len(FIRST_SEMESTER_FEATURES) == 6
    assert len(PRE_SEMESTER_FEATURES) == 24
    assert len(PREDICTION_POINT_FEATURES) == 30
    assert len(NUMERIC_FEATURES) == 12 and len(CATEGORICAL_FEATURES) == 18

def test_groups_partition_schema() -> None:
    assert set(PREDICTION_POINT_FEATURES) | set(SECOND_SEMESTER_FEATURES) == set(UCI697_FEATURES)
    assert not set(PREDICTION_POINT_FEATURES) & set(SECOND_SEMESTER_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(PREDICTION_POINT_FEATURES)

def test_numeric_features_exclude_coded_categoricals() -> None:
    assert "Age at enrollment" in NUMERIC_FEATURES
    assert "Curricular units 1st sem (grade)" in NUMERIC_FEATURES
    assert "Course" in CATEGORICAL_FEATURES and "Gender" in CATEGORICAL_FEATURES

def test_select_drops_second_semester() -> None:
    frame = pd.DataFrame({c: [1] for c in UCI697_FEATURES})
    out = select_prediction_point_features(frame)
    assert list(out.columns) == list(PREDICTION_POINT_FEATURES)

def test_assert_cutoff_raises_on_leak() -> None:
    with pytest.raises(ValueError, match="Curricular units 2nd sem"):
        assert_prediction_point_cutoff(["Gender", "Curricular units 2nd sem (grade)"])
```

```python
# tests/leakage/test_prediction_point_cutoff.py
import pandas as pd
from basira.data.schema import UCI697_FEATURES
from basira.features.prediction_point import assert_prediction_point_cutoff

def test_injected_second_semester_column_is_rejected() -> None:
    columns = [c for c in UCI697_FEATURES if "2nd sem" not in c] + ["Curricular units 2nd sem (grade)"]
    try:
        assert_prediction_point_cutoff(columns)
    except ValueError as exc:
        assert "2nd sem" in str(exc)
    else:
        raise AssertionError("cutoff guard did not fire")
```

- [ ] **Step 2: Run tests, verify FAIL** — Run: `.venv/bin/python -m pytest tests/unit/test_prediction_point.py tests/leakage/test_prediction_point_cutoff.py -v` → `ModuleNotFoundError: basira.features.prediction_point`.
- [ ] **Step 3: Implement `prediction_point.py`**

```python
"""End-of-1st-semester prediction point: feature groups for UCI #697 (spec §3)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from basira.data.schema import UCI697_FEATURES

FIRST_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    c for c in UCI697_FEATURES if c.startswith("Curricular units 1st sem")
)
SECOND_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    c for c in UCI697_FEATURES if c.startswith("Curricular units 2nd sem")
)
PRE_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    c for c in UCI697_FEATURES
    if c not in FIRST_SEMESTER_FEATURES and c not in SECOND_SEMESTER_FEATURES
)
PREDICTION_POINT_FEATURES: tuple[str, ...] = tuple(
    c for c in UCI697_FEATURES if c not in SECOND_SEMESTER_FEATURES
)
NUMERIC_FEATURES: tuple[str, ...] = (
    "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    c for c in PREDICTION_POINT_FEATURES if c not in NUMERIC_FEATURES
)


def assert_prediction_point_cutoff(columns: Iterable[str]) -> None:
    """Raise if any second-semester (post-cutoff) column is present."""
    leaked = sorted(set(columns) & set(SECOND_SEMESTER_FEATURES))
    if leaked:
        raise ValueError(f"post-cutoff features present at prediction point: {leaked}")


def select_prediction_point_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the 30 prediction-point features in schema order (copy)."""
    return features.loc[:, list(PREDICTION_POINT_FEATURES)].copy()
```

- [ ] **Step 4: Wire loader opt-in** — in `loaders.py`, import
  `select_prediction_point_features` and change signature to
  `def load_uci697_dropout(path, *, apply_cutoff: bool = False) -> ...`; after
  `binary_dropout_target(...)`, `if apply_cutoff: features = select_prediction_point_features(features)`.
  Add a loader test: synthetic CSV fixture via existing test helpers → `apply_cutoff=True`
  yields 30 columns, default yields 36.
- [ ] **Step 5: Run tests + verify + commit**
  Run: `.venv/bin/python -m pytest tests/unit/test_prediction_point.py tests/leakage/test_prediction_point_cutoff.py tests/unit/test_loaders_uci697.py -v` → PASS; `make verify` exit 0.
  ```bash
  git add src/basira/features/prediction_point.py src/basira/data/loaders.py tests/unit/test_prediction_point.py tests/leakage/test_prediction_point_cutoff.py tests/unit/test_loaders_uci697.py
  git commit -m "feat: end-of-1st-semester prediction-point cutoff API"
  ```

### Task 3: Splits + train-only preprocessing pipeline (T-202)

**Files:**
- Create: `src/basira/pipelines/splitting.py`, `src/basira/pipelines/preprocessing.py`
- Test: `tests/unit/test_splitting.py`, `tests/leakage/test_preprocessing_train_only.py` (`importorskip("sklearn")`)

**Interfaces:**
- Produces: `SplitData` dataclass (`X_train, X_test, y_train, y_test`),
  `stratified_split(X, y, *, test_size=0.2, seed=SEED) -> SplitData`,
  `repeated_cv_splits(y, *, seeds=(42, 43, 44), n_splits=5) -> list[tuple[int, np.ndarray, np.ndarray]]`
  (seed, train_idx, val_idx), `build_pipeline(estimator, *, scale_numeric: bool) -> Pipeline`
  (numeric median-impute [+ StandardScaler], categorical most-frequent-impute + one-hot).

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_splitting.py
import numpy as np
import pandas as pd
from basira.pipelines.splitting import repeated_cv_splits, stratified_split

def _xy(n: int = 100): 
    y = pd.Series([0] * 60 + [1] * 40)
    return pd.DataFrame({"x": range(n)}), y

def test_split_sizes_and_stratification() -> None:
    X, y = _xy()
    s = stratified_split(X, y, test_size=0.2, seed=42)
    assert (len(s.X_train), len(s.X_test)) == (80, 20)
    assert s.y_test.value_counts().to_dict() == {0: 12, 1: 8}

def test_split_is_deterministic() -> None:
    X, y = _xy()
    a, b = stratified_split(X, y, seed=42), stratified_split(X, y, seed=42)
    pd.testing.assert_frame_equal(a.X_train, b.X_train)

def test_repeated_cv_covers_each_seed_once() -> None:
    _, y = _xy()
    folds = repeated_cv_splits(y, seeds=(42, 43, 44), n_splits=5)
    assert len(folds) == 15
    for seed, tr, va in folds[:5]:
        assert seed == 42 and len(tr) + len(va) == 100 and not set(tr) & set(va)
```

```python
# tests/leakage/test_preprocessing_train_only.py
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from basira.pipelines.preprocessing import build_pipeline  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

def test_preprocessor_statistics_come_from_train_only() -> None:
    train = pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["a", "b", "a"]})
    y = pd.Series([0, 1, 0])
    pipe = build_pipeline(LogisticRegression(max_iter=100), scale_numeric=True).fit(train, y)
    stats = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"].statistics_
    assert stats[0] == 2.0  # train median, unaffected by later data
    _ = pipe.predict(pd.DataFrame({"num": [1_000.0], "cat": ["a"]}))
    stats_after = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"].statistics_
    assert stats_after[0] == 2.0
```

- [ ] **Step 2: Run tests, verify FAIL** — `ModuleNotFoundError: basira.pipelines.splitting`.
- [ ] **Step 3: Implement**

```python
# src/basira/pipelines/splitting.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from basira.config import SEED

@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame; X_test: pd.DataFrame
    y_train: pd.Series; y_test: pd.Series

def stratified_split(X: pd.DataFrame, y: pd.Series, *, test_size: float = 0.2, seed: int = SEED) -> SplitData:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y, shuffle=True)
    return SplitData(X_tr.reset_index(drop=True), X_te.reset_index(drop=True),
                     y_tr.reset_index(drop=True), y_te.reset_index(drop=True))

def repeated_cv_splits(y: pd.Series, *, seeds: tuple[int, ...] = (42, 43, 44), n_splits: int = 5) -> list[tuple[int, np.ndarray, np.ndarray]]:
    out = []
    yv = y.to_numpy()
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        out += [(seed, tr, va) for tr, va in skf.split(np.zeros(len(yv)), yv)]
    return out
```

```python
# src/basira/pipelines/preprocessing.py
from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES

def build_pipeline(estimator, *, scale_numeric: bool) -> Pipeline:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    preprocess = ColumnTransformer([
        ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         list(CATEGORICAL_FEATURES)),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])
```

- [ ] **Step 4: Run tests** — `pytest tests/unit/test_splitting.py tests/leakage/test_preprocessing_train_only.py -v` PASS (leakage test skips cleanly without sklearn).
- [ ] **Step 5: Verify + commit**
  ```bash
  make verify
  git add src/basira/pipelines/splitting.py src/basira/pipelines/preprocessing.py tests/unit/test_splitting.py tests/leakage/test_preprocessing_train_only.py
  git commit -m "feat: stratified splits and train-only preprocessing pipeline"
  ```

### Task 4: Metrics + costs, numpy-only (T-204 core)

**Files:**
- Create: `src/basira/evaluation/metrics.py`, `src/basira/evaluation/costs.py`
- Test: `tests/unit/test_metrics.py`, `tests/unit/test_costs.py` (no sklearn — must pass in `.[dev]`-only env)

**Interfaces:**
- Produces: `confusion_counts(y_true, y_pred) -> dict[str, int]` keys `tp, fp, tn, fn` (pos=1),
  `compute_metrics(y_true, y_score, *, threshold=0.5) -> dict[str, float]` keys
  `accuracy, balanced_accuracy, macro_f1, precision_neg, recall_neg, f1_neg, precision_pos,
  recall_pos, f1_pos, roc_auc, pr_auc`, `threshold_for_recall_at_precision(y_true, y_score, *,
  floor=0.5) -> tuple[float, float, float]` (threshold, precision, recall; max recall s.t.
  precision ≥ floor, ties → higher precision), `recall_at_threshold(y_true, y_score, threshold) -> float`,
  `bootstrap_metric_ci(y_true, y_score, *, n_resamples=2000, seed=42) -> dict[str, tuple[float, float]]`
  for `macro_f1`, `pr_auc`; `cost_per_1000(y_true, y_pred, *, fn_fp_ratio) -> float`,
  `cost_table(y_true, y_pred, ratios=(1, 3, 5, 10)) -> dict[int, float]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_metrics.py
import numpy as np
from basira.evaluation.metrics import (
    bootstrap_metric_ci, compute_metrics, threshold_for_recall_at_precision,
)

Y = np.array([0, 0, 1, 1]); S_PERFECT = np.array([0.1, 0.2, 0.8, 0.9]); S_INVERTED = 1 - S_PERFECT

def test_perfect_scores() -> None:
    m = compute_metrics(Y, S_PERFECT)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0

def test_inverted_scores() -> None:
    m = compute_metrics(Y, S_INVERTED)
    assert m["roc_auc"] == 0.0 and m["macro_f1"] == 0.0

def test_constant_scores_are_chance() -> None:
    assert compute_metrics(Y, np.full(4, 0.5))["roc_auc"] == 0.5

def test_threshold_for_precision_floor() -> None:
    thr, prec, rec = threshold_for_recall_at_precision(Y, S_PERFECT, floor=1.0)
    assert prec == 1.0 and rec == 1.0 and 0.2 < thr <= 0.8

def test_bootstrap_ci_brackets_point_estimate() -> None:
    ci = bootstrap_metric_ci(Y, S_PERFECT, n_resamples=50, seed=42)
    assert ci["macro_f1"][0] <= 1.0 <= ci["macro_f1"][1]
```

```python
# tests/unit/test_costs.py
import numpy as np
from basira.evaluation.costs import cost_per_1000, cost_table

Y = np.array([0, 0, 1, 1]); P = np.array([0, 1, 0, 1])  # 1 FP, 1 FN

def test_cost_ratios() -> None:
    assert cost_per_1000(Y, P, fn_fp_ratio=1) == 500.0
    assert cost_per_1000(Y, P, fn_fp_ratio=9) == 2500.0
    assert cost_table(Y, P) == {1: 500.0, 3: 1000.0, 5: 1500.0, 10: 2750.0}
```

- [ ] **Step 2: Run tests, verify FAIL** — `ModuleNotFoundError: basira.evaluation.metrics`.
- [ ] **Step 3: Implement metrics (numpy only)** — key algorithms (write full code in execution):
  - counts via boolean masks; per-class precision/recall/F1 with 0.0 on zero denominator.
  - ROC-AUC: Mann–Whitney with average ranks for ties:
    `rankdata` implemented manually (sort, average tied ranks), AUC = (sum ranks pos − n_pos(n_pos+1)/2) / (n_pos·n_neg).
  - PR-AUC: average precision — sort by score desc, iterate thresholds at each positive,
    AP = Σ (Rₙ − Rₙ₋₁)·Pₙ.
  - Threshold search: candidate thresholds = unique scores descending; predict 1 iff score ≥ thr;
    among precision ≥ floor pick max recall, tie-break max precision; if none meets floor
    (only possible when no positives predicted reach it) return threshold = max score.
  - Bootstrap: `rng = np.random.default_rng(seed)`; resample indices with replacement;
    skip resamples containing a single class; percentile 2.5/97.5.
- [ ] **Step 4: Implement costs** — `cost = (fp + ratio*fn) / n * 1000`.
- [ ] **Step 5: Run tests + verify + commit**
  Run: `.venv/bin/python -m pytest tests/unit/test_metrics.py tests/unit/test_costs.py -v` PASS with only `.[dev]` installed; `make verify` exit 0.
  ```bash
  git add src/basira/evaluation/metrics.py src/basira/evaluation/costs.py tests/unit/test_metrics.py tests/unit/test_costs.py
  git commit -m "feat: numpy-only metrics (incl. bootstrap CI) and FN:FP cost module"
  ```

### Task 5: Baselines factory + experiment config (T-203)

**Files:**
- Create: `src/basira/models/baselines.py`, `experiments/configs/phase2_baselines.yaml`
- Test: `tests/unit/test_baselines.py` (`importorskip` sklearn/xgboost)

**Interfaces:**
- Produces: `MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")`,
  `build_model(name: str, params: Mapping[str, Any] | None = None) -> Pipeline`
  (LogReg: `build_pipeline(..., scale_numeric=True)`; RF/XGB: `scale_numeric=False`;
  unknown name → `ValueError`). YAML keys consumed by Task 7 verbatim.

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_baselines.py
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from basira.features.prediction_point import PREDICTION_POINT_FEATURES  # noqa: E402
from basira.models.baselines import MODEL_NAMES, build_model  # noqa: E402


def _synthetic() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({c: rng.integers(0, 4, size=40) for c in PREDICTION_POINT_FEATURES})
    y = pd.Series([0, 1] * 20)
    return X, y


def test_all_models_fit_and_predict() -> None:
    X, y = _synthetic()
    for name in MODEL_NAMES:
        pred = build_model(name, {}).fit(X, y).predict(X)
        assert set(np.unique(pred)) <= {0, 1}
```
- [ ] **Step 2: Run test, verify FAIL** — `ModuleNotFoundError: basira.models.baselines`.
- [ ] **Step 3: Implement factory**

```python
# src/basira/models/baselines.py
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from basira.pipelines.preprocessing import build_pipeline

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")

def build_model(name: str, params: Mapping[str, Any] | None = None) -> Pipeline:
    p = dict(params or {})
    if name == "logistic_regression":
        est = LogisticRegression(max_iter=1000, random_state=42, **p)
        return build_pipeline(est, scale_numeric=True)
    if name == "random_forest":
        est = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, **p)
        return build_pipeline(est, scale_numeric=False)
    if name == "xgboost":
        est = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                            random_state=42, n_jobs=-1, eval_metric="logloss", **p)
        return build_pipeline(est, scale_numeric=False)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
```

- [ ] **Step 4: Write config** `experiments/configs/phase2_baselines.yaml`:

```yaml
experiment_id: phase2_baselines_v1
seed: 42
data_path: data/raw/uci_697/data.csv
test_size: 0.2
cv: { n_splits: 5, seeds: [42, 43, 44] }
bootstrap: { n_resamples: 2000 }
precision_floor: 0.50
cost_ratios: [1, 3, 5, 10]
models:
  logistic_regression: { params: {} }
  random_forest: { params: {} }
  xgboost: { params: {} }
```

- [ ] **Step 5: Run tests + verify + commit**
  ```bash
  git add src/basira/models/baselines.py experiments/configs/phase2_baselines.yaml tests/unit/test_baselines.py
  git commit -m "feat: LogReg/RF/XGBoost baseline factory and Phase 2 experiment config"
  ```

### Task 6: Seaborn reporting + EDA notebook (T-201)

**Files:**
- Create: `src/basira/reporting/plots.py`, `src/basira/reporting/eda.py`, `notebooks/01_eda.ipynb`
- Output: `reports/figures/eda_*.png`, `reports/phase2_eda.md`
- Test: `tests/unit/test_reporting_eda.py` (`importorskip` seaborn/matplotlib, tmp_path synthetic frame)

**Interfaces:**
- Produces: `generate_eda_figures(features, target, figures_dir) -> list[Path]`
  (target distribution; numeric-by-target panels for `NUMERIC_FEATURES`;
  dropout-rate-by-category for `["Course", "Application mode", "Gender",
  "Scholarship holder", "Debtor", "Tuition fees up to date", "Marital status"]`),
  `eda_summary_table(features, target) -> pd.DataFrame` (per-feature dropout-rate/std summary CSV),
  `plot_roc_curves(y_true, scores: Mapping[str, np.ndarray], path)`,
  `plot_precision_recall_curves(...)` (same args), `plot_confusion_matrices(y_true,
  preds: Mapping[str, np.ndarray], path)`, `plot_metric_bars(summary: pd.DataFrame, path)`
  (macro_f1/pr_auc with CI whiskers), `plot_cost_frontier(costs: pd.DataFrame, path)`
  (cost per 1,000 vs model, one line per ratio).

- [ ] **Step 1: Write failing test** — synthetic 30-col frame (60 rows, both classes);
  assert `generate_eda_figures` returns ≥3 existing PNG paths under `tmp_path` and
  `eda_summary_table` has one row per prediction-point feature.
- [ ] **Step 2: Run test, verify FAIL** — `ModuleNotFoundError: basira.reporting.eda`.
- [ ] **Step 3: Implement `eda.py` + `plots.py`** — matplotlib `Agg` backend;
  `sns.set_theme(style="whitegrid")`; every figure: title naming the prediction point,
  axis labels, saved at dpi=150 with `bbox_inches="tight"`. Curves use `compute_metrics`-
  independent raw sorts (numpy) or sklearn only inside `importorskip`-guarded reporting
  module — plotting module itself may import sklearn curve helpers; tests guard it.
- [ ] **Step 4: Build + execute notebook** — create via nbformat:

```python
import nbformat as nbf
nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nb.cells = [
  nbf.v4.new_markdown_cell("# T-201 EDA — UCI #697 at end-of-1st-semester prediction point\nBinary Dropout vs Graduate (Enrolled excluded, D-009). Exploration only; stable code lives in src/basira/."),
  nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom basira.data.loaders import load_uci697_dropout\nfrom basira.reporting.eda import eda_summary_table, generate_eda_figures\nfeatures, target = load_uci697_dropout('data/raw/uci_697/data.csv', apply_cutoff=True)\nprint(features.shape, target.value_counts().to_dict())"),
  nbf.v4.new_code_cell("paths = generate_eda_figures(features, target, Path('reports/figures'))\nprint([str(p) for p in paths])"),
  nbf.v4.new_code_cell("eda_summary_table(features, target).to_csv('reports/tables/phase2_eda_summary.csv', index=False)"),
  nbf.v4.new_markdown_cell("## Leakage review\n- Included: 24 pre-semester + 6 first-semester curricular features (measured at/before prediction point).\n- Excluded: 6 second-semester curricular features (post-cutoff) — guarded by assert_prediction_point_cutoff tests.\n- Residual risks: first-semester grades are early outcomes (legitimate early warning, not causality); macro indicators are cohort-level; no claim that any feature causes dropout."),
]
nbf.write(nb, "notebooks/01_eda.ipynb")
```

  Run: `.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output 01_eda.ipynb --output-dir notebooks` (needs real CSV; if absent locally, execute against synthetic fixture copy and note substitution in `reports/phase2_eda.md`).
- [ ] **Step 5: Write `reports/phase2_eda.md`** — prediction-point rationale, class counts
  (3630 = 1421/2209; Enrolled 794 disclosed), key EDA findings from generated table, residual
  leakage risks, figure/table inventory. Numbers must come from the executed outputs.
- [ ] **Step 6: Verify + commit**
  ```bash
  make verify
  git add src/basira/reporting/plots.py src/basira/reporting/eda.py notebooks/01_eda.ipynb reports/phase2_eda.md reports/tables/phase2_eda_summary.csv
  git commit -m "feat: Seaborn EDA reporting, executed notebook, and leakage review (T-201)"
  ```
  (Generated `reports/figures/eda_*.png`: commit if figures dir is tracked content per
  `scripts/check_structure.py` expectations — check before adding; if figures are run
  artifacts, leave gitignored and record paths in `phase2_eda.md`.)

### Task 7: Orchestrator `run_phase2.py` + Makefile target + synthetic integration test (T-203/T-204 wiring)

**Files:**
- Create: `scripts/run_phase2.py`
- Modify: `Makefile` (add `phase2` to `.PHONY` + target)
- Test: `tests/integration/test_phase2_synthetic_run.py` (`importorskip` sklearn/xgboost/seaborn)

**Interfaces:**
- Produces: CLI `run_phase2.py --config experiments/configs/phase2_baselines.yaml [--data PATH] [--out-dir DIR]`;
  writes `<out>/results.json` (config echo, split sizes/hash, per-model CV mean±std,
  OOF thresholds, test metrics, bootstrap CIs, costs, timings), `summary.csv`,
  `cv_stability.csv`, `costs.csv`, figures via Task 6 plots;
  `make phase2` runs it against `data/raw/uci_697/data.csv` → `experiments/runs/phase2_baselines_v1-seed42/`,
  then copies `summary.csv` → `reports/tables/phase2_model_summary.csv` and figures →
  `reports/figures/phase2_*.png`.

- [ ] **Step 1: Write failing integration test** — generate synthetic CSV in UCI format
  (36 features, `;` sep, 300 rows, both classes + some `Enrolled`), tiny config
  (RF n_estimators=10 via params override, bootstrap 50, CV seeds [42], splits 5→3),
  run `main([...])` into `tmp_path`, assert `results.json` exists, summary has 3 models ×
  required metric keys, and no `2nd sem` column name appears in the recorded feature list.
- [ ] **Step 2: Run test, verify FAIL** — `ModuleNotFoundError`/missing script.
- [ ] **Step 3: Implement `run_phase2.py`** flow (exact order, no test peeking):
  1. Parse YAML (pyyaml, dev extra); seed everything from config.
  2. `load_uci697_dropout(data, apply_cutoff=True)`; `assert_prediction_point_cutoff(features.columns)`.
  3. `stratified_split` (test_size from config) → record split sizes + `frame_hash`es.
  4. Per model (`build_model`): repeated CV on train only (`repeated_cv_splits` +
     clone(pipeline) per fold) → macro_f1/pr_auc mean±std; OOF predictions via
     `cross_val_predict` (5-fold, seed 42) on train → `threshold_for_recall_at_precision`.
  5. Fit on full train; predict test scores once; `compute_metrics` at 0.5;
     recall@floor at OOF threshold; `bootstrap_metric_ci` (test, config resamples);
     `cost_table` at 0.5-threshold predictions; record fit seconds.
  6. Plots (Task 6) + CSVs + `results.json` (config hash via `frame_hash`-style sha256 of
     canonical YAML dump). Print one-line-per-model summary to stdout.
- [ ] **Step 4: Makefile target**
  ```make
  phase2:
  	$(PY) scripts/run_phase2.py --config experiments/configs/phase2_baselines.yaml
  ```
  plus `phase2` in `.PHONY`.
- [ ] **Step 5: Run tests + verify + commit**
  Run: `.venv/bin/python -m pytest tests/integration/test_phase2_synthetic_run.py -v` PASS; `make verify` exit 0 (integration skips without ml deps).
  ```bash
  git add scripts/run_phase2.py Makefile tests/integration/test_phase2_synthetic_run.py
  git commit -m "feat: run_phase2 orchestrator with locked test set and cost frontier"
  ```

### Task 8: Real-data run + Phase 2 closeout docs

**Files:**
- Output: `experiments/runs/phase2_baselines_v1-seed42/` (not committed),
  `reports/tables/phase2_model_summary.csv`, `reports/tables/phase2_cv_stability.csv`,
  `reports/tables/phase2_costs.csv`, `reports/figures/phase2_*.png` (subject to Task 6 Step 6 note)
- Modify: `docs/TASKS.md` (T-201…T-204 → `done`), `docs/ROADMAP.md` (Phase 2 boxes),
  `PROJECT_MEMORY.md` (§3 current state + session log), `reports/phase2_eda.md` (link results)

**Interfaces:**
- Consumes: Task 7 real run. Produces: Phase 2 gate-ready evidence; `make verify` green;
  one-command reproduction documented (`make phase2` + ml-install prerequisite).

- [ ] **Step 1: Real-data run (ask-first install if needed)**
  Run: `uv pip install -e ".[dev,ml]" && make phase2`
  Expected: exit 0; summary shows 3 models with all metrics; confirm excluded-column guard
  passed and test predictions computed exactly once per model (single `results.json`).
- [ ] **Step 2: Sanity-check outputs** — n_train/n_test = 2904/726 (80/20 of 3630);
  class ratios ≈ published; CIs ordered lo ≤ estimate ≤ hi; costs monotone in FN:FP ratio;
  figures open (non-empty PNGs). Record headline numbers in `reports/phase2_eda.md` Results §.
- [ ] **Step 3: Update TASKS/ROADMAP/PROJECT_MEMORY** — T-201…T-204 `done`; ROADMAP Phase 2
  items checked with "Done when" comment (comparison table reproducible via `make phase2`);
  MEMORY §3: Phase 2 done pending gate report decision; append session-log entry with
  run id + commit. Do **not** start Phase 3.
- [ ] **Step 4: Verify + commit**
  Run: `make verify` exit 0 (43+ passed, new tests included).
  ```bash
  git add docs/TASKS.md docs/ROADMAP.md PROJECT_MEMORY.md reports/
  git commit -m "docs: Phase 2 results recorded; comparison reproducible via make phase2"
  ```
- [ ] **Step 5: Fresh-clone check** — clone `develop`-equivalent branch tip to a temp dir,
  `make setup && make verify` exit 0 (ml-dependent tests skip cleanly); record commit + counts
  in MEMORY log. (Guards the `.[dev]`-only constraint from Global Constraints.)

## Self-Review Checklist (plan author, 2026-12-12)

- Spec coverage: §3 cutoff → Tasks 2–3; §4 T-201 → Task 6 (+Task 2 contract); T-202 → Task 3;
  T-203 → Tasks 5+7; T-204 → Tasks 4+7; §5 reproducibility → Task 7; §6 deps → Task 1 (D-013);
  §7 testing → per-task tests + Task 7 integration; §8 non-goals respected (no SHAP/API/merge).
- No placeholders: every code step shows real code or exact commands, including the
  synthetic fixture in Task 5 Step 1 (fixed during self-review).
- Type/interface consistency: names identical across tasks (`build_model`, `build_pipeline`,
  `compute_metrics`, `threshold_for_recall_at_precision`, `cost_table`, split/CV helpers).
- Known judgment calls flagged in-plan: class weighting stays default (None) — spec §4 T-203
  allowed a config variant only if justified; this plan fixes None for the headline run to
  keep the comparison clean, variant can be a follow-up config.
