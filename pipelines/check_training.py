"""Umbral de calidad para el entrenamiento rápido de CI.

Falla si el modelo elegido se pasa de un error máximo en prueba, si no mejora
claramente a la mejor referencia en validación o si el intervalo deja de cubrir
lo que promete. Con los datos de CI (5.000 órdenes, --quick) el ganador ronda
los 32 € en prueba y mejora un 20 % a la mejor referencia.
"""

import argparse
import json
import sys
from pathlib import Path


def problems(metadata, max_test_mae=40.0, min_gain=0.10, coverage=(0.85, 0.97)):
    found = []
    test_mae = metadata["test_metrics"]["cost_mae"]
    if test_mae > max_test_mae:
        found.append(f"MAE de prueba {test_mae:.2f} € > {max_test_mae:.2f} €")
    best_reference = min(metadata["references"], key=lambda r: r["cost_mae"])
    gain = 1 - metadata["validation_cost_mae"] / best_reference["cost_mae"]
    if gain < min_gain:
        found.append(
            f"Mejora de {gain:.1%} sobre {best_reference['name']}; mínimo {min_gain:.0%}"
        )
    observed = metadata["test_coverage"]["cost"]
    if not coverage[0] <= observed <= coverage[1]:
        found.append(f"Cobertura del intervalo {observed:.1%} fuera de {coverage}")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--max-test-mae", type=float, default=40.0)
    parser.add_argument("--min-gain", type=float, default=0.10)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    found = problems(metadata, args.max_test_mae, args.min_gain)
    print(
        json.dumps(
            {
                "model": metadata["model"],
                "test_cost_mae": metadata["test_metrics"]["cost_mae"],
                "test_coverage": metadata["test_coverage"]["cost"],
                "problems": found,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    sys.exit(1 if found else 0)
