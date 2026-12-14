"""Report-table reader and train-only predictor for the Phase 4 API.

The report service only reads committed CSV summaries, so every read endpoint
works from a clean clone. The predictor lazily trains the RQ3-selected
Logistic Regression pipeline on the locked **training** split when the raw UCI
CSV is present locally; it never fits on test rows.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from basira.config import ROOT, SEED
from basira.features.prediction_point import (
    NUMERIC_FEATURES,
    OPTIONAL_FEATURES,
    PREDICTION_POINT_FEATURES,
    assert_prediction_point_cutoff,
)

SELECTED_MODEL = "logistic_regression"
# Stage H (D-025): probabilities within this band of the 0.5 demo threshold
# are flagged near-threshold. The threshold is a demo decision policy,
# separate from the probability estimate itself.
NEAR_THRESHOLD_BAND = 0.1


def is_near_threshold(probability: float, band: float = NEAR_THRESHOLD_BAND) -> bool:
    return abs(float(probability) - 0.5) <= float(band)


def _norm_code(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    # numpy scalars without importing numpy typing helpers here
    item = getattr(value, "item", None)
    if callable(item):
        try:
            native = item()
        except (TypeError, ValueError):
            return value
        return _norm_code(native)
    return value


class PredictorUnavailable(RuntimeError):
    """Raised when the predictor cannot be trained from local inputs."""


def default_reports_dir() -> Path:
    return Path(os.environ.get("BASIRA_REPORTS_DIR", ROOT / "reports" / "tables"))


def default_data_path() -> Path:
    return Path(os.environ.get("BASIRA_DATA_PATH", ROOT / "data" / "raw" / "uci_697" / "data.csv"))


class ReportService:
    """Read committed Phase 2–4 report tables as JSON-ready rows."""

    def __init__(self, reports_dir: str | Path) -> None:
        self.reports_dir = Path(reports_dir)

    def rows(self, name: str) -> list[dict[str, Any]]:
        path = self.reports_dir / name
        if not path.is_file():
            return []
        frame = pd.read_csv(path)
        return frame.where(pd.notna(frame), None).to_dict(orient="records")

    def performance_models(self) -> list[dict[str, Any]]:
        return self.rows("phase2_model_summary.csv")

    def costs(self) -> list[dict[str, Any]]:
        return self.rows("phase2_costs.csv")

    def frontier(self) -> list[dict[str, Any]]:
        return self.rows("rq3_cost_frontier.csv")

    def outliers(self) -> list[dict[str, Any]]:
        return self.rows("rq1_outliers.csv")

    def transfer(self) -> list[dict[str, Any]]:
        return self.rows("rq2_transfer.csv")

    def shap_importance(self, model: str | None = None) -> list[dict[str, Any]]:
        rows = self.rows("rq4_shap_importance.csv")
        if model is None:
            return rows
        return [row for row in rows if str(row.get("model")) == model]

    def shap_stability(self) -> list[dict[str, Any]]:
        return self.rows("rq4_shap_stability.csv")

    def local_cases(self) -> list[dict[str, Any]]:
        return self.rows("rq4_local_cases.csv")

    def fairness(self) -> list[dict[str, Any]]:
        return self.rows("phase4_fairness.csv")

    def selected_row(self) -> dict[str, Any]:
        for row in self.frontier():
            if row.get("variant") == "baseline" and str(row.get("selected")).lower() == "true":
                return row
        return {}

    def summary(self, *, prediction_ready: bool) -> dict[str, Any]:
        selected = self.selected_row()
        return {
            "selected_model": str(selected.get("model", SELECTED_MODEL)),
            "cv_macro_f1_mean": selected.get("cv_macro_f1_mean"),
            "test_macro_f1": selected.get("test_macro_f1"),
            "fit_seconds": selected.get("fit_seconds"),
            "model_size": selected.get("model_size"),
            "prediction_ready": prediction_ready,
            "positioning": "production-oriented research prototype",
        }

    def model_info(self, *, prediction_ready: bool) -> dict[str, Any]:
        selected = self.selected_row()
        return {
            "model": str(selected.get("model", SELECTED_MODEL)),
            "variant": selected.get("variant", "baseline"),
            "cv_macro_f1_mean": selected.get("cv_macro_f1_mean"),
            "cv_macro_f1_std": selected.get("cv_macro_f1_std"),
            "cv_pr_auc_mean": selected.get("cv_pr_auc_mean"),
            "fit_seconds": selected.get("fit_seconds"),
            "model_size": selected.get("model_size"),
            "test_macro_f1": selected.get("test_macro_f1"),
            "test_pr_auc": selected.get("test_pr_auc"),
            "cost_1": selected.get("cost_1"),
            "cost_3": selected.get("cost_3"),
            "cost_5": selected.get("cost_5"),
            "cost_10": selected.get("cost_10"),
            "prediction_ready": prediction_ready,
            "trained_on": "locked UCI train split only (seed 42)",
        }


class Predictor:
    """Lazy Logistic Regression predictor fitted on train rows only."""

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)
        self._pipeline: Any | None = None
        # Locked-train baselines for omitted optional features, computed
        # from the same training split the pipeline is fitted on.
        self._baseline: dict[str, Any] = {}
        # Locked-train categorical values, used to surface unseen codes
        # the one-hot encoder would otherwise ignore silently (Stage H).
        self._categorical_values: dict[str, set[Any]] = {}

    def ready(self) -> bool:
        """Check local inputs without fitting the model.

        Validation reads the CSV and verifies the cutoff schema; the pipeline is
        fitted lazily on the first prediction. This keeps ``/health`` read-only
        and prevents malformed local data from surfacing as a 500.
        """
        if self._pipeline is not None:
            return True
        if not self.data_path.is_file():
            return False
        try:
            from basira.data.loaders import load_uci697_dropout
            from basira.models.baselines import MODEL_NAMES
        except ImportError:  # pragma: no cover - exercised only without ml extra
            return False
        if SELECTED_MODEL not in MODEL_NAMES:
            return False
        try:
            features, _ = load_uci697_dropout(self.data_path, apply_cutoff=True)
        except Exception:
            return False
        return list(features.columns) == list(PREDICTION_POINT_FEATURES)

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if not self.data_path.is_file():
            raise PredictorUnavailable(
                "training data not found. Place the UCI #697 CSV at the "
                "configured data path or set BASIRA_DATA_PATH."
            )
        try:
            from basira.data.loaders import load_uci697_dropout
            from basira.models.baselines import build_model
            from basira.pipelines.splitting import stratified_split
        except ImportError as exc:  # pragma: no cover - exercised only without ml extra
            raise PredictorUnavailable(
                'the ml extra is not installed; run: uv pip install -e ".[dev,ml,api]"'
            ) from exc

        try:
            features, target = load_uci697_dropout(self.data_path, apply_cutoff=True)
            split = stratified_split(features, target, test_size=0.2, seed=SEED)
            self._pipeline = build_model(SELECTED_MODEL).fit(split.X_train, split.y_train)
            for column in PREDICTION_POINT_FEATURES:
                series = split.X_train[column]
                value = series.median() if column in NUMERIC_FEATURES else series.mode().iloc[0]
                self._baseline[column] = value.item() if hasattr(value, "item") else value
                if column not in NUMERIC_FEATURES:
                    self._categorical_values[column] = {_norm_code(v) for v in series.tolist()}
        except Exception as exc:
            raise PredictorUnavailable(f"failed to prepare the predictor: {exc}") from exc
        return self._pipeline

    @staticmethod
    def _coerce_code(value: Any) -> Any:
        """Normalize integral categorical codes sent as 9500.0 / "9500" / true."""
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                parsed = float(value.strip())
            except ValueError:
                return value
            return int(parsed) if parsed.is_integer() else value
        return value

    def _prepare_row(self, features: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Validate one payload and fill omitted optional features.

        Post-cutoff and unknown keys are rejected; missing/null core
        features are rejected; missing/null optional features are filled
        with locked-train baselines and reported in the imputed list.
        """
        assert_prediction_point_cutoff(features.keys())
        expected = set(PREDICTION_POINT_FEATURES)
        extra = sorted(set(features) - expected)
        if extra:
            raise ValueError(f"unexpected features: {extra}")

        row: dict[str, Any] = {}
        imputed: list[str] = []
        missing: list[str] = []
        for column in PREDICTION_POINT_FEATURES:
            raw = features.get(column)
            is_absent = (
                column not in features
                or raw is None
                or (isinstance(raw, float) and math.isnan(raw))
            )
            if is_absent:
                if column in OPTIONAL_FEATURES:
                    row[column] = self._baseline[column]
                    imputed.append(column)
                else:
                    missing.append(column)
            else:
                row[column] = raw
        if missing:
            raise ValueError(f"missing required features: {sorted(missing)}")
        return row, imputed

    def predict_detailed(self, features: dict[str, Any]) -> tuple[float, list[str]]:
        probability, imputed, _unsupported = self.predict_with_contract(features)
        return probability, imputed

    def predict_with_contract(self, features: dict[str, Any]) -> tuple[float, list[str], list[str]]:
        """Predict plus contract metadata: imputed and unsupported features.

        Unsupported = categorical codes absent from the locked training
        split. The encoder ignores them (all-zero one-hot); the contract
        surfaces them instead of scoring silently.
        """
        pipeline = self._ensure_pipeline()
        row, imputed = self._prepare_row(features)
        for column in PREDICTION_POINT_FEATURES:
            if column not in NUMERIC_FEATURES:
                row[column] = self._coerce_code(row[column])
        unsupported = [
            column
            for column in PREDICTION_POINT_FEATURES
            if column not in NUMERIC_FEATURES
            and column in self._categorical_values
            and _norm_code(row[column]) not in self._categorical_values[column]
        ]
        frame = pd.DataFrame([row], columns=list(PREDICTION_POINT_FEATURES))
        for column in NUMERIC_FEATURES:
            try:
                frame[column] = pd.to_numeric(frame[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"feature {column!r} must be numeric: {features[column]!r}"
                ) from exc
        with warnings.catch_warnings():
            # Unseen UCI codes are expected input (encoder ignores them);
            # keep the warning out of server logs for those cases.
            warnings.filterwarnings("ignore", message="Found unknown categories.*")
            scores = pipeline.predict_proba(frame)
        return float(scores[0, 1]), imputed, unsupported

    def predict(self, features: dict[str, Any]) -> float:
        probability, _imputed = self.predict_detailed(features)
        return probability
