import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from taller.registry import Registry

from .generate import prepare
from .lifecycle import check_scenario, detect_drift, evaluate, retrain, simulate_traffic
from .train import train

ACTIONS = ["prepare", "baseline", "traffic", "drift", "retrain", "record"]


def execute(action, folder, price_factor=None):
    """Cada tarea del DAG; el escenario llega del parámetro del DAG (PRICE_FACTOR)."""
    folder = Path(folder)
    data, artifacts = folder / "data", folder / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    factor = float(price_factor or os.getenv("PRICE_FACTOR", "1.2"))
    check_scenario(factor)
    if action == "prepare":
        if not (data / "manifest.json").exists():
            prepare(data)
        return json.loads((data / "manifest.json").read_text())
    if action == "baseline":
        current = Registry(artifacts / "registry").current()
        return current if current else train(data, artifacts)
    if action == "traffic":
        return simulate_traffic(artifacts, factor)
    if action == "drift":
        return detect_drift(data, artifacts)
    if action == "retrain":
        return retrain(data, artifacts, factor)
    if action == "record":
        current = Registry(artifacts / "registry").current()
        drift = json.loads((artifacts / "reports/drift-summary.json").read_text())
        before = drift["reference_model_version"]
        result = {
            "completed_at": datetime.now(UTC).isoformat(),
            "price_factor": factor,
            "model_version_before": before,
            "model_version": current["version"],
            "drift_detected": drift["retraining_requested"],
            "promoted": current["version"] != before,
            "market_evaluation": evaluate(artifacts, before, factor),
            "synthetic": True,
        }
        (artifacts / "airflow-result.json").write_text(json.dumps(result, indent=2))
        return result
    raise ValueError("Acción no admitida")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--folder", default="/shared")
    args = parser.parse_args()
    print(json.dumps(execute(args.action, args.folder), indent=2))
