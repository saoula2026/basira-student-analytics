"""V2 Stage H predict-contract tests: near-threshold + unsupported features.

Additive contract (D-025): complete-profile probabilities are unchanged; the
response additionally separates the probability estimate from the 0.5 demo
decision policy (`near_threshold`) and surfaces unseen categorical codes the
encoder would otherwise ignore silently (`unsupported_features`).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from fastapi.testclient import TestClient  # noqa: E402

from basira.api.app import create_app  # noqa: E402
from basira.api.service import NEAR_THRESHOLD_BAND, is_near_threshold  # noqa: E402
from basira.data.loaders import load_uci697_dropout  # noqa: E402
from basira.data.schema import UCI697_FLOAT_FEATURES, UCI697_INT_FEATURES  # noqa: E402
from basira.features.prediction_point import (  # noqa: E402
    CATEGORICAL_FEATURES,
    PREDICTION_POINT_FEATURES,
)


def _write_synthetic_csv(path: Path) -> Path:
    import numpy as np

    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for column in UCI697_INT_FEATURES:
        data[column] = rng.integers(0, 5, size=300)
    for column in UCI697_FLOAT_FEATURES:
        data[column] = rng.normal(10.0, 2.0, size=300)
    data["Target"] = ["Dropout"] * 120 + ["Graduate"] * 120 + ["Enrolled"] * 60
    pd.DataFrame(data).to_csv(path, sep=";", index=False)
    return path


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    data_path = _write_synthetic_csv(tmp_path / "synthetic.csv")
    return TestClient(create_app(reports_dir=tmp_path / "tables", data_path=data_path))


@pytest.fixture()
def valid_features(tmp_path: Path) -> dict[str, object]:
    data_path = _write_synthetic_csv(tmp_path / "synthetic.csv")
    features, _ = load_uci697_dropout(data_path, apply_cutoff=True)
    row = features.iloc[0]
    return {column: row[column].item() for column in PREDICTION_POINT_FEATURES}


def test_near_threshold_band_boundaries() -> None:
    assert NEAR_THRESHOLD_BAND == pytest.approx(0.1)
    assert is_near_threshold(0.5)
    assert is_near_threshold(0.5 - NEAR_THRESHOLD_BAND)
    assert is_near_threshold(0.5 + NEAR_THRESHOLD_BAND)
    assert not is_near_threshold(0.5 - NEAR_THRESHOLD_BAND - 0.01)
    assert not is_near_threshold(0.95)


def test_complete_profile_response_has_contract_fields(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    response = client.post("/api/v1/predict", json={"features": valid_features})
    assert response.status_code == 200, response.text
    body = response.json()
    probability = body["dropout_probability"]
    assert body["near_threshold"] == (abs(probability - 0.5) <= NEAR_THRESHOLD_BAND)
    assert body["unsupported_features"] == []
    # Existing fields unchanged in shape.
    assert body["predicted_label"] == int(probability >= 0.5)
    assert body["threshold"] == 0.5
    assert body["imputed_count"] == 0


def test_unseen_course_is_reported_not_silent(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload["Course"] = 999999
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "Course" in body["unsupported_features"]
    assert 0.0 <= body["dropout_probability"] <= 1.0


def test_all_unseen_categoricals_are_listed(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    for column in CATEGORICAL_FEATURES:
        payload[column] = 999999
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(CATEGORICAL_FEATURES) <= set(body["unsupported_features"])


def test_omitted_optional_keeps_contract_fields(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload.pop("GDP")
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["imputed_count"] == 1
    assert "near_threshold" in body
    assert body["unsupported_features"] == []
