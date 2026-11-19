from importlib.metadata import PackageNotFoundError

import numpy as np
import pytest
from mlflow.tracking import MlflowClient

import pipelines.train as training
from pipelines.check_training import problems
from pipelines.generate import generate, prepare
from pipelines.references import GroupMedianRegressor
from pipelines.train import MODEL_NAME, REFERENCES, metrics, select, train
from taller.domain import FEATURES, TARGETS


def test_metrics_report_r2_and_relative_error():
    actual = np.array([[100.0, 1.0], [200.0, 2.0], [300.0, 3.0]])
    prediction = np.array([[110.0, 1.0], [190.0, 2.5], [300.0, 3.0]])
    score = metrics(actual, prediction)
    assert score["cost_mae"] == pytest.approx(20 / 3)
    assert score["cost_rmse"] == pytest.approx((200 / 3) ** 0.5)
    assert score["cost_r2"] == pytest.approx(1 - 200 / 20000)
    assert score["cost_mape"] == pytest.approx((0.1 + 0.05) / 3)
    assert score["hours_mae"] == pytest.approx(0.5 / 3)


def test_group_median_reference_uses_matching_orders_and_falls_back():
    frame = generate(400, 3)
    reference = GroupMedianRegressor().fit(frame[FEATURES], frame[TARGETS].to_numpy())
    first = frame.iloc[[0]]
    same = frame[
        (frame.repair == first.repair.item())
        & (frame.brand == first.brand.item())
        & (frame.part == first.part.item())
        & (frame.severity == first.severity.item())
    ]
    assert reference.predict(first[FEATURES])[0, 0] == pytest.approx(
        same.cost_eur.median()
    )
    unseen = first.assign(brand="Desconocida")
    assert np.allclose(
        reference.predict(unseen[FEATURES])[0], frame[TARGETS].median().to_numpy()
    )


def report(name, mae, std, size, role="candidate"):
    return {
        "name": name,
        "role": role,
        "cost_mae": mae,
        "cv_cost_mae_std": std,
        "size_bytes": size,
    }


def test_selection_breaks_ties_within_noise_with_the_smaller_model():
    reports = [
        report("median", 200.0, 3.0, 1, role="reference"),
        report("random_forest", 31.9, 0.4, 9000),
        report("xgboost", 24.34, 0.3, 500),
        report("lightgbm", 24.20, 0.3, 700),
    ]
    winner, selection = select(reports)
    assert winner["name"] == "xgboost"
    assert selection["best_validation"] == "lightgbm"
    assert selection["tied"] == ["xgboost", "lightgbm"]


def test_selection_keeps_the_best_when_the_gap_exceeds_the_noise():
    reports = [
        report("xgboost", 25.0, 0.3, 500),
        report("lightgbm", 24.2, 0.3, 700),
    ]
    winner, selection = select(reports)
    assert winner["name"] == "lightgbm"
    assert selection["tied"] == ["lightgbm"]


def test_training_registers_only_the_winner_with_its_data(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    prepare(tmp_path / "data", count=1500)
    metadata = train(tmp_path / "data", tmp_path / "artifacts", quick=True)
    assert metadata["promoted"]
    assert metadata["model"] == metadata["selection"]["winner"]
    assert {r["name"] for r in metadata["references"]} == set(REFERENCES)
    assert all("cv_cost_mae_std" in r for r in metadata["candidates"])
    assert [d["file"] for d in metadata["training_data"]] == ["train.parquet"]
    assert metadata["training_data"][0]["rows"] == metadata["train_rows"]
    assert metadata["drift_reference"]["file"] == "train.parquet"
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    assert [v.run_id for v in versions] == [metadata["mlflow_run_id"]]
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    assert int(champion.version) == metadata["mlflow_model_version"]
    assert champion.tags["local_version"] == metadata["version"]
    inputs = client.get_run(metadata["mlflow_run_id"]).inputs.dataset_inputs
    assert {i.dataset.name for i in inputs} == {"train.parquet", "validation.parquet"}


def test_training_data_must_live_in_the_data_folder(tmp_path):
    prepare(tmp_path / "data", count=300)
    outside = tmp_path / "outside.parquet"
    generate(50, 2).to_parquet(outside)
    with pytest.raises(ValueError):
        train(tmp_path / "data", tmp_path / "artifacts", extra_data=outside, quick=True)


def test_ci_quality_gate_flags_a_degraded_training():
    metadata = {
        "model": "lightgbm",
        "validation_cost_mae": 30.0,
        "test_metrics": {"cost_mae": 31.0},
        "test_coverage": {"cost": 0.91},
        "references": [{"name": "ridge", "cost_mae": 40.0}],
    }
    assert problems(metadata) == []
    worse = {**metadata, "validation_cost_mae": 38.0, "test_metrics": {"cost_mae": 45}}
    assert len(problems(worse)) == 2
    uncovered = {**metadata, "test_coverage": {"cost": 0.7}}
    assert len(problems(uncovered)) == 1


def test_linux_cpu_build_of_xgboost_is_recorded_with_its_real_name(monkeypatch):
    def fake_version(name):
        if name == "xgboost":
            raise PackageNotFoundError(name)
        return "3.4.1"

    monkeypatch.setattr(training, "version", fake_version)
    assert training.installed("xgboost") == ("xgboost-cpu", "3.4.1")
    assert training.installed("lightgbm") == ("lightgbm", "3.4.1")
