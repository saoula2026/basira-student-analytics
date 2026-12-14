"""FastAPI application over committed reports plus a train-only predictor.

Run locally with:
    uv pip install -e ".[dev,ml,api]"
    make api

Read endpoints serve committed `reports/tables/*.csv` summaries and work from a
clean clone. `POST /api/v1/predict` returns 503 until the raw UCI CSV is
available locally (see `BASIRA_DATA_PATH`); it never trains on test rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from basira.api.schemas import HealthResponse, PredictRequest, PredictResponse
from basira.api.service import (
    SELECTED_MODEL,
    Predictor,
    PredictorUnavailable,
    ReportService,
    default_data_path,
    default_reports_dir,
    is_near_threshold,
)


def create_app(
    reports_dir: str | Path | None = None,
    data_path: str | Path | None = None,
) -> FastAPI:
    reports = ReportService(reports_dir or default_reports_dir())
    predictor = Predictor(data_path or default_data_path())

    app = FastAPI(
        title="Basira API",
        description=(
            "Cost-aware, explainable student-analytics research prototype: "
            "Phase 2–4 report tables plus a train-only dropout predictor."
        ),
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "selected_model": SELECTED_MODEL,
            "prediction_ready": predictor.ready(),
        }

    @app.get("/api/v1/summary")
    def summary() -> dict[str, Any]:
        return reports.summary(prediction_ready=predictor.ready())

    @app.get("/api/v1/performance/models")
    def performance_models() -> list[dict[str, Any]]:
        return reports.performance_models()

    @app.get("/api/v1/performance/costs")
    def performance_costs() -> list[dict[str, Any]]:
        return reports.costs()

    @app.get("/api/v1/performance/frontier")
    def performance_frontier() -> list[dict[str, Any]]:
        return reports.frontier()

    @app.get("/api/v1/rq/outliers")
    def rq_outliers() -> list[dict[str, Any]]:
        return reports.outliers()

    @app.get("/api/v1/rq/transfer")
    def rq_transfer() -> list[dict[str, Any]]:
        return reports.transfer()

    @app.get("/api/v1/shap/importance")
    def shap_importance(model: str | None = Query(default=None)) -> list[dict[str, Any]]:
        return reports.shap_importance(model)

    @app.get("/api/v1/shap/stability")
    def shap_stability() -> list[dict[str, Any]]:
        return reports.shap_stability()

    @app.get("/api/v1/shap/cases")
    def shap_cases() -> list[dict[str, Any]]:
        return reports.local_cases()

    @app.get("/api/v1/fairness")
    def fairness() -> list[dict[str, Any]]:
        return reports.fairness()

    @app.get("/api/v1/model/info")
    def model_info() -> dict[str, Any]:
        return reports.model_info(prediction_ready=predictor.ready())

    @app.post("/api/v1/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> dict[str, Any]:
        try:
            probability, imputed, unsupported = predictor.predict_with_contract(payload.features)
        except PredictorUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "dropout_probability": probability,
            "predicted_label": int(probability >= 0.5),
            "threshold": 0.5,
            "model": SELECTED_MODEL,
            "imputed_features": imputed,
            "imputed_count": len(imputed),
            "near_threshold": is_near_threshold(probability),
            "unsupported_features": unsupported,
        }

    return app


app = create_app()
