import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

from taller.domain import CATEGORICAL, FEATURES, NUMERIC, TARGETS


def reference_data(data_folder, metadata):
    """Datos contra los que se mide la deriva: la ventana más reciente con la que
    se entrenó el modelo en producción, comprobada con su huella.

    Tras reentrenar con precios nuevos, la referencia pasa a ser esa ventana y la
    siguiente ejecución no vuelve a pedir un reentrenamiento por el mismo cambio.
    """
    reference = metadata.get("drift_reference")
    if reference is None:
        # Modelos anteriores a este campo: solo conocían el entrenamiento inicial.
        reference = {"file": "train.parquet", "sha256": None}
    path = Path(data_folder) / reference["file"]
    content = path.read_bytes()
    if reference["sha256"] and sha256(content).hexdigest() != reference["sha256"]:
        raise ValueError("Los datos de referencia cambiaron después del entrenamiento")
    return pd.read_parquet(path), {
        "reference_file": reference["file"],
        "reference_model_version": metadata["version"],
    }


def assess(reference, current, folder, context=None):
    if len(reference) < 200 or len(current) < 200:
        raise ValueError("Se necesitan al menos 200 observaciones por muestra")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Las peticiones registradas no traen el importe real; solo se comparan
    # los objetivos cuando están en las dos muestras.
    targets = [t for t in TARGETS if t in reference and t in current]
    columns = FEATURES + targets
    definition = DataDefinition(
        numerical_columns=NUMERIC + targets, categorical_columns=CATEGORICAL
    )
    ref = Dataset.from_pandas(reference[columns], data_definition=definition)
    cur = Dataset.from_pandas(current[columns], data_definition=definition)
    result = Report(
        [
            DataDriftPreset(columns=FEATURES, drift_share=0.2),
            ValueDrift(column="parts_price_index", method="ks", threshold=0.01),
        ]
    ).run(reference_data=ref, current_data=cur)
    values = result.dict()
    metric = next(
        m
        for m in values["metrics"]
        if m["metric_name"].startswith("ValueDrift(column=parts_price_index,method=ks")
    )
    pvalue = float(metric["value"])
    mean_ratio = float(
        current.parts_price_index.mean() / reference.parts_price_index.mean()
    )
    detected = pvalue < 0.01 and abs(mean_ratio - 1) > 0.1
    summary = {
        "at": datetime.now(UTC).isoformat(),
        "critical_feature": "parts_price_index",
        "ks_pvalue": pvalue,
        "practical_mean_shift": mean_ratio - 1,
        "statistical_threshold": 0.01,
        "practical_threshold": 0.1,
        "retraining_requested": detected,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "synthetic": True,
        **(context or {}),
    }
    result.save_html(str(folder / "evidently.html"))
    (folder / "evidently.json").write_text(json.dumps(values, default=float, indent=2))
    (folder / "drift-summary.json").write_text(json.dumps(summary, indent=2))
    return summary
