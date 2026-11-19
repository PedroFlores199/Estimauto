import argparse
import json
from hashlib import sha256
from pathlib import Path

from taller.registry import Registry

from .lifecycle import (
    RECENT_SEED,
    TRAFFIC_SEED,
    detect_drift,
    evaluate,
    retrain,
    simulate_traffic,
)


def run(data_folder, artifact_folder, price_factor=1.2):
    """Una semana del ciclo, de principio a fin, con el escenario de mercado.

    Llegan las peticiones de la semana, se mide la deriva contra los datos del
    champion, se reentrena solo si hace falta y, con las facturas de esas mismas
    órdenes, se compara el error antes y después.
    """
    data, artifacts = Path(data_folder), Path(artifact_folder)
    fixed_hash = sha256((data / "validation.parquet").read_bytes()).hexdigest()
    before = Registry(artifacts / "registry").current()["version"]
    traffic = simulate_traffic(artifacts, price_factor)
    monitoring = detect_drift(data, artifacts)
    candidate = None
    if monitoring["retraining_requested"]:
        candidate = retrain(data, artifacts, price_factor)
    evaluation = evaluate(artifacts, before, price_factor)
    if sha256((data / "validation.parquet").read_bytes()).hexdigest() != fixed_hash:
        raise ValueError("La validación fija cambió durante el experimento")
    report = {
        "synthetic": True,
        "scenario": f"Parts component prices x{price_factor}; labor rates unchanged",
        "price_factor": price_factor,
        "traffic": traffic,
        "evaluation_rows": evaluation["evaluation_rows"],
        "heldout_seed": TRAFFIC_SEED,
        "retraining_seed": RECENT_SEED,
        "heldout_not_used_for_training": True,
        "fixed_validation_unchanged": True,
        "fixed_validation_sha256": fixed_hash,
        "drift": monitoring,
        "retrained": candidate is not None,
        "before": evaluation["before"],
        "after": evaluation["after"],
        "promoted": bool(candidate and candidate["promoted"]),
        "improvement_pct": evaluation["improvement_pct"],
    }
    (artifacts / "market-experiment.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--price-factor", type=float, default=1.2)
    a = p.parse_args()
    run(a.data, a.artifacts, a.price_factor)
