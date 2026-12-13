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
from basira.features.prediction_point import PREDICTION_POINT_FEATURES  # noqa: E402


def _write_reports(tables: Path) -> Path:
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"model": "logistic_regression", "macro_f1": 0.891, "pr_auc": 0.945},
            {"model": "random_forest", "macro_f1": 0.894, "pr_auc": 0.943},
        ]
    ).to_csv(tables / "phase2_model_summary.csv", index=False)
    pd.DataFrame([{"model": "logistic_regression", "ratio": 1, "cost_per_1000": 103.3}]).to_csv(
        tables / "phase2_costs.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "variant": "baseline",
                "cv_macro_f1_mean": 0.879,
                "fit_seconds": 0.115,
                "model_size": 235,
                "selected": True,
            },
            {
                "model": "xgboost",
                "variant": "baseline",
                "cv_macro_f1_mean": 0.879,
                "fit_seconds": 0.569,
                "model_size": 7252,
                "selected": False,
            },
        ]
    ).to_csv(tables / "rq3_cost_frontier.csv", index=False)
    pd.DataFrame(
        [{"model": "logistic_regression", "detector": "none", "macro_f1_mean": 0.881}]
    ).to_csv(tables / "rq1_outliers.csv", index=False)
    pd.DataFrame(
        [{"scenario": "uci_to_oulad", "source": "UCI", "target": "OULAD", "macro_f1": 0.802}]
    ).to_csv(tables / "rq2_transfer.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "feature": "approved",
                "mean_abs_shap": 2.7,
                "rank": 1,
            },
            {"model": "xgboost", "feature": "tuition", "mean_abs_shap": 1.7, "rank": 1},
        ]
    ).to_csv(tables / "rq4_shap_importance.csv", index=False)
    pd.DataFrame(
        [{"model": "logistic_regression", "seed_a": 42, "seed_b": 43, "spearman": 1.0}]
    ).to_csv(tables / "rq4_shap_stability.csv", index=False)
    pd.DataFrame(
        [
            {
                "case_label": "case-1",
                "category": "true_positive_high_risk",
                "test_position": 3,
                "feature": "approved",
                "contribution": 1.25,
                "rank": 1,
            }
        ]
    ).to_csv(tables / "rq4_local_cases.csv", index=False)
    return tables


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
    tables = _write_reports(tmp_path / "tables")
    data_path = _write_synthetic_csv(tmp_path / "synthetic.csv")
    return TestClient(create_app(reports_dir=tables, data_path=data_path))


def _valid_features(data_path: Path) -> dict[str, object]:
    features, _ = load_uci697_dropout(data_path, apply_cutoff=True)
    row = features.iloc[0]
    return {column: row[column].item() for column in PREDICTION_POINT_FEATURES}


def test_health_reports_selected_model_and_readiness(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["selected_model"] == "logistic_regression"
    assert body["prediction_ready"] is True


def test_summary_uses_selected_frontier_row(client: TestClient) -> None:
    response = client.get("/api/v1/summary")

    assert response.status_code == 200
    body = response.json()
    assert body["selected_model"] == "logistic_regression"
    assert body["model_size"] == 235


def test_performance_and_cost_endpoints_echo_tables(client: TestClient) -> None:
    models = client.get("/api/v1/performance/models")
    costs = client.get("/api/v1/performance/costs")

    assert models.status_code == 200
    assert [row["model"] for row in models.json()] == ["logistic_regression", "random_forest"]
    assert costs.status_code == 200
    assert costs.json()[0]["cost_per_1000"] == pytest.approx(103.3)


def test_shap_importance_filters_by_model(client: TestClient) -> None:
    response = client.get("/api/v1/shap/importance", params={"model": "xgboost"})

    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 1
    assert rows[0]["feature"] == "tuition"


def test_fairness_endpoint_echoes_rows(client: TestClient, tmp_path: Path) -> None:
    pd.DataFrame(
        [
            {
                "attribute": "Scholarship holder",
                "group": "1",
                "n": 795,
                "prevalence": 0.136,
                "accuracy": 0.908,
                "macro_f1": 0.761,
                "precision_pos": 0.778,
                "recall_pos": 0.454,
            }
        ]
    ).to_csv(tmp_path / "tables" / "phase4_fairness.csv", index=False)

    response = client.get("/api/v1/fairness")

    assert response.status_code == 200
    assert response.json()[0]["recall_pos"] == pytest.approx(0.454)


def test_missing_fairness_table_returns_empty_list(client: TestClient) -> None:
    response = client.get("/api/v1/fairness")

    assert response.status_code == 200
    assert response.json() == []


def test_predict_returns_probability(client: TestClient, tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    features = _valid_features(data_path)

    response = client.post("/api/v1/predict", json={"features": features})

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["dropout_probability"] <= 1.0
    assert body["predicted_label"] == int(body["dropout_probability"] >= 0.5)
    assert body["model"] == "logistic_regression"


def test_predict_rejects_post_cutoff_feature(client: TestClient, tmp_path: Path) -> None:
    features = _valid_features(tmp_path / "synthetic.csv")
    features["Curricular units 2nd sem (approved)"] = 3

    response = client.post("/api/v1/predict", json={"features": features})

    assert response.status_code == 422


def test_predict_rejects_missing_feature(client: TestClient, tmp_path: Path) -> None:
    features = _valid_features(tmp_path / "synthetic.csv")
    del features["Gender"]

    response = client.post("/api/v1/predict", json={"features": features})

    assert response.status_code == 422


def test_predict_unavailable_without_data(tmp_path: Path) -> None:
    tables = _write_reports(tmp_path / "tables")
    missing_client = TestClient(create_app(reports_dir=tables, data_path=tmp_path / "missing.csv"))
    features = {column: 1 for column in PREDICTION_POINT_FEATURES}

    response = missing_client.post("/api/v1/predict", json={"features": features})

    assert response.status_code == 503
    health = missing_client.get("/health")
    assert health.json()["prediction_ready"] is False


def test_unreadable_data_reports_not_ready_and_returns_503(tmp_path: Path) -> None:
    tables = _write_reports(tmp_path / "tables")
    bad_data = tmp_path / "bad.csv"
    pd.DataFrame({"Target": ["Dropout"], "Only": [1]}).to_csv(bad_data, sep=";", index=False)
    bad_client = TestClient(
        create_app(reports_dir=tables, data_path=bad_data),
        raise_server_exceptions=False,
    )
    features = {column: 1 for column in PREDICTION_POINT_FEATURES}

    health = bad_client.get("/health")
    prediction = bad_client.post("/api/v1/predict", json={"features": features})

    assert health.status_code == 200
    assert health.json()["prediction_ready"] is False
    assert prediction.status_code == 503
