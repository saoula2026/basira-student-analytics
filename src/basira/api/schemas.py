"""Pydantic request/response schemas for the Basira API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    selected_model: str
    prediction_ready: bool


class PredictRequest(BaseModel):
    features: dict[str, Any]


class PredictResponse(BaseModel):
    dropout_probability: float = Field(ge=0.0, le=1.0)
    predicted_label: int
    threshold: float = 0.5
    model: str
    # Optional features the user omitted (or sent as null) and the server
    # filled with locked-train baselines. Empty for complete profiles.
    imputed_features: list[str] = Field(default_factory=list)
    imputed_count: int = Field(default=0, ge=0)
    # Stage H (additive): probability within NEAR_THRESHOLD_BAND of the
    # 0.5 demo threshold (policy), and categorical codes unseen in the
    # locked training split that the encoder ignored.
    near_threshold: bool = False
    unsupported_features: list[str] = Field(default_factory=list)
