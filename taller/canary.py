"""Decide el siguiente paso del canary con las métricas del router.

Criterio (escrito antes de mirar los datos):
- Hasta que el challenger no tenga MIN_REQUESTS intentos, se espera.
- Si su tasa de errores (5xx o sin respuesta) supera la del champion en más de
  ERROR_MARGIN, o su p95 de latencia es más de LATENCY_RATIO veces el del
  champion, se revierte: CHALLENGER_PERCENT=0.
- Si no, se sube el tráfico: 10 % → 50 % → 100 %. Al 100 %, el challenger pasa
  a ser el champion.

Mide la salud del servicio, no la calidad del modelo: el error en euros solo se
conoce cuando llega la factura, y eso lo vigila la evaluación del ciclo de vida.
"""

import argparse
import json
from collections import defaultdict

import httpx
from prometheus_client.parser import text_string_to_metric_families

MIN_REQUESTS = 1000
ERROR_MARGIN = 0.001
LATENCY_RATIO = 1.2
STEPS = [10, 50, 100]


def p95(buckets, total):
    """Percentil 95 a partir de los cubos acumulados de un histograma."""
    if not total:
        return None
    target = 0.95 * total
    lower_bound, lower_count = 0.0, 0.0
    for bound, count in sorted(buckets.items()):
        if count >= target:
            if bound == float("inf"):
                return lower_bound
            share = (target - lower_count) / max(count - lower_count, 1e-12)
            return lower_bound + (bound - lower_bound) * share
        lower_bound, lower_count = bound, count
    return lower_bound


def lane_stats(metrics_text):
    stats = defaultdict(lambda: {"requests": 0.0, "errors": 0.0, "buckets": {}})
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == "taller_router_predictions_total":
                lane = stats[sample.labels["lane"]]
                lane["requests"] += sample.value
                if sample.labels["outcome"] in ["5xx", "error"]:
                    lane["errors"] += sample.value
            elif sample.name == "taller_router_prediction_seconds_bucket":
                bound = float(sample.labels["le"])
                stats[sample.labels["lane"]]["buckets"][bound] = sample.value
    return {
        name: {
            "requests": lane["requests"],
            "error_rate": lane["errors"] / lane["requests"] if lane["requests"] else 0,
            "p95_seconds": p95(
                lane["buckets"], max(lane["buckets"].values(), default=0)
            ),
        }
        for name, lane in stats.items()
    }


def decide(stats, percent, min_requests=MIN_REQUESTS):
    champion = stats.get("champion")
    challenger = stats.get("challenger")
    if not champion or not challenger or challenger["requests"] < min_requests:
        return {"action": "wait", "percent": percent}
    if challenger["error_rate"] > champion["error_rate"] + ERROR_MARGIN:
        return {"action": "rollback", "percent": 0, "reason": "errores"}
    if (
        challenger["p95_seconds"] is not None
        and champion["p95_seconds"]
        and challenger["p95_seconds"] > LATENCY_RATIO * champion["p95_seconds"]
    ):
        return {"action": "rollback", "percent": 0, "reason": "latencia"}
    following = next((step for step in STEPS if step > percent), 100)
    return {
        "action": "promote" if following == 100 else "increase",
        "percent": following,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-url", default="http://127.0.0.1:5110/metrics")
    parser.add_argument("--percent", type=int, default=10)
    parser.add_argument("--min-requests", type=int, default=MIN_REQUESTS)
    args = parser.parse_args()
    stats = lane_stats(httpx.get(args.metrics_url, timeout=10).text)
    decision = decide(stats, args.percent, args.min_requests)
    decision["apply"] = {
        "wait": "Esperar a que el challenger acumule más peticiones",
        "increase": "kubectl -n taller set env deployment/router "
        f"CHALLENGER_PERCENT={decision['percent']}",
        "rollback": "kubectl -n taller set env deployment/router CHALLENGER_PERCENT=0",
        "promote": "kubectl -n taller set env deployment/champion "
        "MODEL_VERSION=<versión del challenger> y después CHALLENGER_PERCENT=0",
    }[decision["action"]]
    print(json.dumps({"lanes": stats, "decision": decision}, indent=2))
