"""End-to-end predict contract tests (frontend payload -> API -> pipeline).

Covers the Part 4 alignment: complete profiles, omitted/null optional
features imputed from locked-train baselines, missing core features as
clean 422s, unseen UCI codes handled without 500s, and no raw local
paths in error responses. Synthetic CSVs only; the real locked split and
model weights are untouched.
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
from basira.data.loaders import load_uci697_dropout  # noqa: E402
from basira.data.schema import UCI697_FLOAT_FEATURES, UCI697_INT_FEATURES  # noqa: E402
from basira.features.prediction_point import (  # noqa: E402
    NUMERIC_FEATURES,
    PREDICTION_POINT_FEATURES,
)
from basira.pipelines.splitting import stratified_split  # noqa: E402

OPTIONAL = (
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
)


def _write_synthetic_csv(path: Path) -> Path:
    import numpy as np

    rng = np.random.default_rng(42)
    rows = 300
    data: dict[str, object] = {}
    for column in UCI697_INT_FEATURES:
        data[column] = rng.integers(0, 5, size=rows)
    for column in UCI697_FLOAT_FEATURES:
        data[column] = rng.normal(10.0, 2.0, size=rows)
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


def _train_baseline(data_path: Path, column: str) -> object:
    features, target = load_uci697_dropout(data_path, apply_cutoff=True)
    split = stratified_split(features, target, test_size=0.2, seed=42)
    series = split.X_train[column]
    if column in NUMERIC_FEATURES:
        return float(series.median())
    mode_value = series.mode().iloc[0]
    return mode_value.item() if hasattr(mode_value, "item") else mode_value


def test_complete_profile_round_trip_reports_no_imputation(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    response = client.post("/api/v1/predict", json={"features": valid_features})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["dropout_probability"] <= 1.0
    assert body["imputed_count"] == 0
    assert body["imputed_features"] == []


def test_omitted_optional_features_are_imputed_with_train_baselines(
    client: TestClient, valid_features: dict[str, object], tmp_path: Path
) -> None:
    omitted = dict(valid_features)
    for column in ("GDP", "Mother's occupation"):
        del omitted[column]

    response = client.post("/api/v1/predict", json={"features": omitted})
    assert response.status_code == 200
    body = response.json()
    assert sorted(body["imputed_features"]) == ["GDP", "Mother's occupation"]
    assert body["imputed_count"] == 2

    explicit = dict(omitted)
    data_path = tmp_path / "synthetic.csv"
    for column in ("GDP", "Mother's occupation"):
        explicit[column] = _train_baseline(data_path, column)
    explicit_response = client.post("/api/v1/predict", json={"features": explicit})
    assert explicit_response.status_code == 200
    assert explicit_response.json()["dropout_probability"] == pytest.approx(
        body["dropout_probability"]
    )


def test_null_optional_feature_is_imputed(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload["Inflation rate"] = None
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200
    assert response.json()["imputed_features"] == ["Inflation rate"]


def test_missing_core_feature_is_clean_422_without_paths(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    del payload["Gender"]
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 422
    assert "/home/" not in response.text
    assert "Traceback" not in response.text


def test_null_core_feature_is_422(client: TestClient, valid_features: dict[str, object]) -> None:
    payload = dict(valid_features)
    payload["Age at enrollment"] = None
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 422


def test_unseen_categorical_code_does_not_crash(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload["Course"] = 424242
    payload["Nacionality"] = 21  # in the full dataset, unseen in this synthetic train
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200


def test_string_encoded_codes_are_coerced(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload["Course"] = str(payload["Course"])
    numeric_response = client.post("/api/v1/predict", json={"features": valid_features})
    string_response = client.post("/api/v1/predict", json={"features": payload})
    assert string_response.status_code == 200
    assert string_response.json()["dropout_probability"] == pytest.approx(
        numeric_response.json()["dropout_probability"]
    )


def test_malformed_core_numeric_is_clean_422(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = dict(valid_features)
    payload["Age at enrollment"] = "not-a-number"
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 422
    assert "/home/" not in response.text


def test_unknown_and_post_cutoff_keys_are_422(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    extra = dict(valid_features)
    extra["Not A Feature"] = 1
    assert client.post("/api/v1/predict", json={"features": extra}).status_code == 422

    leaked = dict(valid_features)
    leaked["Curricular units 2nd sem (grade)"] = 12.0
    assert client.post("/api/v1/predict", json={"features": leaked}).status_code == 422


def test_all_optional_features_may_be_omitted_together(
    client: TestClient, valid_features: dict[str, object]
) -> None:
    payload = {k: v for k, v in valid_features.items() if k not in OPTIONAL}
    response = client.post("/api/v1/predict", json={"features": payload})
    assert response.status_code == 200
    assert sorted(response.json()["imputed_features"]) == sorted(OPTIONAL)
