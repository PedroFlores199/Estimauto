from datetime import UTC, datetime, timedelta

from pipelines.generate import prepare
from pipelines.lifecycle import detect_drift, evaluate, retrain, simulate_traffic
from pipelines.train import train
from taller.registry import Registry

WEEK_1 = datetime(2026, 11, 2, 9, tzinfo=UTC)
WEEK_2 = WEEK_1 + timedelta(days=8)


def test_two_weeks_retrain_once_and_then_stop(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    data, artifacts = tmp_path / "data", tmp_path / "artifacts"
    prepare(data, count=2000)
    initial = train(data, artifacts, quick=True)

    # Semana 1: las piezas suben un 20 % y las peticiones lo reflejan.
    traffic = simulate_traffic(artifacts, 1.2, count=600, now=WEEK_1)
    assert traffic["model_version"] == initial["version"]
    drift = detect_drift(data, artifacts, now=WEEK_1)
    assert drift["retraining_requested"]
    assert drift["reference_file"] == "train.parquet"
    assert drift["window_sources"] == {"simulated": 600}
    candidate = retrain(data, artifacts, 1.2, count=3000, quick=True)
    assert candidate["promoted"]
    assert candidate["drift_reference"]["file"] == "market-training-1.20.parquet"
    evaluation = evaluate(artifacts, initial["version"], 1.2, count=600)
    assert evaluation["after"]["version"] == candidate["version"]
    assert evaluation["improvement_pct"] > 0

    # Semana 2: los precios siguen igual; el champion ya los conoce.
    simulate_traffic(artifacts, 1.2, count=600, now=WEEK_2)
    drift = detect_drift(data, artifacts, now=WEEK_2)
    assert drift["retraining_requested"] is False
    assert drift["reference_model_version"] == candidate["version"]
    assert drift["current_rows"] == 600
    assert Registry(artifacts / "registry").current()["version"] == candidate["version"]


def test_drift_waits_for_enough_requests(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    data, artifacts = tmp_path / "data", tmp_path / "artifacts"
    prepare(data, count=600)
    train(data, artifacts, quick=True)
    simulate_traffic(artifacts, 1.2, count=50, now=WEEK_1)
    drift = detect_drift(data, artifacts, now=WEEK_1)
    assert drift["retraining_requested"] is False
    assert "mínimo" in drift["reason"]
    assert (artifacts / "reports/drift-summary.json").exists()
