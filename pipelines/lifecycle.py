"""Pasos del ciclo de vida que comparten el DAG de Airflow y el experimento local.

En producción, el registro de peticiones lo llena la API (PREDICTION_LOG_DIR) y
las facturas reales dan las etiquetas. En la demo no hay tráfico ni facturas, así
que `simulate_traffic` hace pasar por el champion las órdenes de una semana del
escenario de mercado y `market_orders` devuelve esas mismas órdenes con su
importe, como si las facturas hubieran llegado después.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import mean_absolute_error

from monitoring.drift import assess, reference_data
from taller.domain import FEATURES
from taller.prediction_log import PredictionLog
from taller.registry import Registry

from .generate import generate
from .train import train

SCENARIOS = [1.0, 1.2]
MIN_WINDOW_ROWS = 200
WINDOW_DAYS = 7
# Semilla e identificadores distintos de los de entrenamiento (0-49.999 y 50.000-).
TRAFFIC_SEED, TRAFFIC_OFFSET = 47, 100000
RECENT_SEED, RECENT_OFFSET = 44, 50000


def check_scenario(price_factor):
    if price_factor not in SCENARIOS:
        raise ValueError("Escenario no admitido")


def market_orders(price_factor, count=4000):
    return generate(
        count, seed=TRAFFIC_SEED, price_factor=price_factor, offset=TRAFFIC_OFFSET
    )


def simulate_traffic(artifacts, price_factor, count=4000, now=None):
    """Solo para la demo: guarda en el registro de peticiones, con el formato de la
    API, las estimaciones del champion para una semana de órdenes del escenario."""
    check_scenario(price_factor)
    artifacts = Path(artifacts)
    bundle, metadata = Registry(artifacts / "registry").load()
    orders = market_orders(price_factor, count)
    predicted = bundle["model"].predict(orders[FEATURES])
    PredictionLog(artifacts / "predictions").extend(
        orders[FEATURES].to_dict("records"),
        [
            {"cost_eur": round(float(cost), 2), "labor_hours": round(float(hours), 2)}
            for cost, hours in predicted
        ],
        metadata["version"],
        source="simulated",
        at=now,
    )
    return {
        "rows": len(orders),
        "price_factor": price_factor,
        "model_version": metadata["version"],
    }


def detect_drift(data, artifacts, days=WINDOW_DAYS, now=None):
    """Compara las peticiones de los últimos `days` días con los datos del champion."""
    data, artifacts = Path(data), Path(artifacts)
    champion = Registry(artifacts / "registry").current()
    reference, context = reference_data(data, champion)
    window = PredictionLog(artifacts / "predictions").window(days, now)
    context = {
        **context,
        "window_days": days,
        "window_sources": window.source.value_counts().to_dict(),
    }
    if len(window) >= MIN_WINDOW_ROWS:
        return assess(reference, window, artifacts / "reports", context)
    # Con pocas peticiones no se decide nada: ni alarma ni reentrenamiento.
    summary = {
        "at": datetime.now(UTC).isoformat(),
        "critical_feature": "parts_price_index",
        "retraining_requested": False,
        "reason": f"{len(window)} peticiones en la ventana; mínimo {MIN_WINDOW_ROWS}",
        "reference_rows": len(reference),
        "current_rows": len(window),
        "synthetic": True,
        **context,
    }
    (artifacts / "reports").mkdir(parents=True, exist_ok=True)
    (artifacts / "reports/drift-summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def retrain(data, artifacts, price_factor, count=20000, quick=False):
    """Reentrena con órdenes recientes del escenario y pasa la puerta de promoción.

    No vuelve a generar el tráfico ni a medir la deriva: eso ya lo decidió la
    tarea anterior.
    """
    check_scenario(price_factor)
    data = Path(data)
    recent = generate(
        count, seed=RECENT_SEED, price_factor=price_factor, offset=RECENT_OFFSET
    )
    if recent.order_id.max() >= TRAFFIC_OFFSET:
        raise ValueError("Las órdenes de reentrenamiento pisarían las de evaluación")
    path = data / f"market-training-{price_factor:.2f}.parquet"
    recent.to_parquet(path, index=False)
    return train(data, artifacts, extra_data=path, quick=quick)


def evaluate(artifacts, before_version, price_factor, count=4000):
    """Error del modelo anterior y del actual en las órdenes de la ventana, con su
    importe real; ninguna de ellas se usó para entrenar."""
    registry = Registry(Path(artifacts) / "registry")
    orders = market_orders(price_factor, count)
    result = {}
    for moment, metadata in [
        ("before", registry.version_metadata(before_version)),
        ("after", registry.current()),
    ]:
        bundle, metadata = registry.load(metadata)
        predicted = bundle["model"].predict(orders[FEATURES])[:, 0]
        result[moment] = {
            "version": metadata["version"],
            "model": metadata["model"],
            "validation_mae": metadata["validation_cost_mae"],
            "current_market_cost_mae": float(
                mean_absolute_error(orders.cost_eur, predicted)
            ),
        }
    before, after = (result[m]["current_market_cost_mae"] for m in ["before", "after"])
    return {
        "evaluation_rows": len(orders),
        **result,
        "improvement_pct": (before - after) / before * 100,
    }
