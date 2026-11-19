import argparse
import json
import os
import pickle
import platform
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from taller.domain import CATEGORICAL, FEATURES, NUMERIC, TARGETS
from taller.registry import Registry

from .generate import prepare
from .references import GroupMedianRegressor

# Los candidatos compiten por producción; las referencias solo miden cuánto aportan.
CANDIDATES = ["random_forest", "xgboost", "lightgbm"]
REFERENCES = ["median", "group_median", "ridge"]
CV_FOLDS = 5
MODEL_NAME = "TallerRepairEstimator"
LIBRARIES = ["scikit-learn", "pandas", "numpy", "xgboost", "lightgbm"]


def features(scale=False):
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            ("num", Pipeline(numeric), NUMERIC),
        ],
        verbose_feature_names_out=False,
    )


def estimator(name, quick=False):
    if name == "median":
        return DummyRegressor(strategy="median")
    if name == "group_median":
        return GroupMedianRegressor()
    if name == "ridge":
        return Pipeline(
            [("features", features(scale=True)), ("regressor", Ridge(alpha=1.0))]
        )
    if name == "random_forest":
        base = RandomForestRegressor(
            n_estimators=35 if quick else 120,
            max_depth=15,
            min_samples_leaf=2,
            n_jobs=4,
            random_state=42,
        )
    elif name == "xgboost":
        base = XGBRegressor(
            n_estimators=50 if quick else 300,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=4,
            random_state=42,
        )
    elif name == "lightgbm":
        base = LGBMRegressor(
            n_estimators=50 if quick else 320,
            num_leaves=31,
            learning_rate=0.06,
            n_jobs=4,
            random_state=42,
            # Mismo resultado con cualquier número de hilos en una misma plataforma.
            deterministic=True,
            force_row_wise=True,
            verbosity=-1,
        )
    else:
        raise ValueError("Modelo desconocido: " + name)
    return Pipeline(
        [
            ("features", features()),
            ("regressor", MultiOutputRegressor(base, n_jobs=1)),
        ]
    )


def metrics(actual, prediction):
    cost, predicted_cost = actual[:, 0], prediction[:, 0]
    return {
        "cost_mae": float(mean_absolute_error(cost, predicted_cost)),
        "cost_rmse": float(mean_squared_error(cost, predicted_cost) ** 0.5),
        # Proporción de la varianza del coste que explica el modelo.
        "cost_r2": float(r2_score(cost, predicted_cost)),
        # Error relativo medio (0,05 = 5 %); ningún coste generado baja de 130 €.
        "cost_mape": float(mean_absolute_percentage_error(cost, predicted_cost)),
        "hours_mae": float(mean_absolute_error(actual[:, 1], prediction[:, 1])),
    }


def cost_mae(actual, prediction):
    return mean_absolute_error(actual[:, 0], prediction[:, 0])


def cross_validated(model, frame):
    """MAE de coste con validación cruzada de 5 pliegues sobre el entrenamiento."""
    result = cross_validate(
        model,
        frame[FEATURES],
        frame[TARGETS].to_numpy(),
        cv=KFold(CV_FOLDS, shuffle=True, random_state=42),
        scoring=make_scorer(cost_mae, greater_is_better=False),
    )
    scores = -result["test_score"]
    return {
        "cv_cost_mae_mean": float(scores.mean()),
        "cv_cost_mae_std": float(scores.std(ddof=1)),
    }


def select(reports):
    """Elige el candidato que pasará la puerta de promoción.

    Gana el menor MAE de coste en la validación fija. Si otro candidato queda a
    menos de una desviación típica (la de la validación cruzada del mejor), la
    diferencia es ruido: se consideran empatados y gana el que ocupa menos, que
    es el más barato de cargar y servir.
    """
    candidates = [r for r in reports if r["role"] == "candidate"]
    best = min(candidates, key=lambda r: r["cost_mae"])
    tolerance = best["cv_cost_mae_std"]
    tied = [r for r in candidates if r["cost_mae"] - best["cost_mae"] <= tolerance]
    winner = min(tied, key=lambda r: (r["size_bytes"], r["cost_mae"]))
    return winner, {
        "rule": "Menor MAE de validación; empate si la diferencia no supera la "
        "desviación típica de la validación cruzada del mejor; en empate, el "
        "modelo serializado más pequeño",
        "best_validation": best["name"],
        "tolerance_eur": tolerance,
        "tied": [r["name"] for r in tied],
        "winner": winner["name"],
    }


def installed(package):
    """Distribución instalada y su versión; en Linux, XGBoost llega como xgboost-cpu."""
    for name in [package, package + "-cpu"]:
        try:
            return name, version(name)
        except PackageNotFoundError:
            continue
    raise PackageNotFoundError(package)


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        **{package: installed(package)[1] for package in LIBRARIES},
    }


def train(data_folder, artifact_folder, extra_data=None, quick=False):
    started = time.perf_counter()
    data = Path(data_folder)
    artifacts = Path(artifact_folder)
    artifacts.mkdir(parents=True, exist_ok=True)
    if not (data / "manifest.json").exists():
        prepare(data)
    sets = {
        name: pd.read_parquet(data / (name + ".parquet"))
        for name in ["train", "calibration", "validation", "test"]
    }
    training_files = [data / "train.parquet"] + (
        [Path(extra_data)] if extra_data else []
    )
    if any(path.resolve().parent != data.resolve() for path in training_files):
        # La deriva localiza los datos del champion por su nombre en esta carpeta.
        raise ValueError(
            "Los datos de entrenamiento deben estar en la carpeta de datos"
        )
    training_frames = [pd.read_parquet(path) for path in training_files]
    sets["train"] = pd.concat(training_frames, ignore_index=True)
    training_data = [
        {
            "file": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "rows": len(frame),
        }
        for path, frame in zip(training_files, training_frames, strict=True)
    ]
    validation_sha = sha256((data / "validation.parquet").read_bytes()).hexdigest()
    runtime = environment()
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "sqlite:///" + str((artifacts / "mlflow.db").resolve()),
        )
    )
    if mlflow.get_experiment_by_name("TallerMLOps") is None:
        mlflow.create_experiment(
            "TallerMLOps",
            artifact_location=(artifacts / "mlflow-runs").resolve().as_uri(),
        )
    mlflow.set_experiment("TallerMLOps")
    # Con qué datos se entrenó y validó cada ejecución, identificados por su huella.
    datasets = [
        (
            mlflow.data.from_pandas(
                frame, name=source["file"], digest=source["sha256"][:16]
            ),
            "training",
        )
        for source, frame in zip(training_data, training_frames, strict=True)
    ] + [
        (
            mlflow.data.from_pandas(
                sets["validation"],
                name="validation.parquet",
                digest=validation_sha[:16],
            ),
            "validation",
        )
    ]
    reports = []
    trained = {}
    for name in REFERENCES + CANDIDATES:
        role = "candidate" if name in CANDIDATES else "reference"
        with mlflow.start_run(
            run_name=name + ("-market-shift" if extra_data else "-baseline")
        ) as run:
            mlflow.set_tags(
                {
                    "role": role,
                    "platform": runtime["platform"],
                    "python_version": runtime["python"],
                }
            )
            for dataset, context in datasets:
                mlflow.log_input(dataset, context=context)
            model = estimator(name, quick)
            tick = time.perf_counter()
            cv = cross_validated(model, sets["train"])
            cv_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            model.fit(sets["train"][FEATURES], sets["train"][TARGETS].to_numpy())
            seconds = time.perf_counter() - tick
            validation = model.predict(sets["validation"][FEATURES])
            score = metrics(sets["validation"][TARGETS].to_numpy(), validation)
            mlflow.log_params(
                {
                    "candidate": name,
                    "role": role,
                    "train_rows": len(sets["train"]),
                    "validation_sha256": validation_sha,
                    "cv_folds": CV_FOLDS,
                    "synthetic": True,
                    "quick": quick,
                    "market_shift_training": bool(extra_data),
                }
            )
            mlflow.log_metrics({**score, **cv})
            report = {
                "name": name,
                "role": role,
                "run_id": run.info.run_id,
                "seconds": round(seconds, 2),
                "cv_seconds": round(cv_seconds, 2),
                **score,
                **cv,
            }
            if role == "candidate":
                signature = infer_signature(
                    sets["validation"][FEATURES].head(2),
                    model.predict(sets["validation"][FEATURES].head(2)),
                )
                info = mlflow.sklearn.log_model(
                    model,
                    name="model",
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                    signature=signature,
                    input_example=sets["validation"][FEATURES].head(2),
                    pip_requirements=[
                        "{}=={}".format(*installed(package))
                        for package in ["scikit-learn", "pandas", "xgboost", "lightgbm"]
                    ],
                )
                report["model_uri"] = info.model_uri
                report["size_bytes"] = len(pickle.dumps(model))
                mlflow.log_metric("size_bytes", report["size_bytes"])
                trained[name] = model
            reports.append(report)
            print(json.dumps(report), flush=True)
    winner, selection = select(reports)
    model = trained[winner["name"]]
    # Al registro de MLflow solo va el candidato que se propone para producción.
    registered = mlflow.register_model(winner["model_uri"], MODEL_NAME)
    calibration_prediction = model.predict(sets["calibration"][FEATURES])
    actual = sets["calibration"][TARGETS].to_numpy()
    scales = np.maximum(np.abs(calibration_prediction), np.array([50.0, 0.5]))
    scores = np.abs(actual - calibration_prediction) / scales
    quantile_level = min(1.0, np.ceil((len(scores) + 1) * 0.9) / len(scores))
    quantiles = np.quantile(scores, quantile_level, axis=0, method="higher")
    test_prediction = model.predict(sets["test"][FEATURES])
    test_actual = sets["test"][TARGETS].to_numpy()
    test_score = metrics(test_actual, test_prediction)
    coverage = (
        np.abs(test_actual - test_prediction)
        <= np.maximum(np.abs(test_prediction), [50.0, 0.5]) * quantiles
    ).mean(axis=0)
    metadata = {
        "version": datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8],
        "created_at": datetime.now(UTC).isoformat(),
        "model": winner["name"],
        "mlflow_run_id": winner["run_id"],
        "mlflow_model_version": int(registered.version),
        "validation_cost_mae": winner["cost_mae"],
        "validation_sha256": validation_sha,
        "test_metrics": test_score,
        "test_coverage": {"cost": float(coverage[0]), "hours": float(coverage[1])},
        "interval_nominal": 0.9,
        "quantiles": quantiles.tolist(),
        "train_rows": len(sets["train"]),
        "training_data": training_data,
        # La deriva se mide contra la ventana más reciente con la que se entrenó.
        "drift_reference": {
            key: training_data[-1][key] for key in ["file", "sha256", "rows"]
        },
        "synthetic": True,
        "features": FEATURES,
        "selection": selection,
        "candidates": [r for r in reports if r["role"] == "candidate"],
        "references": [r for r in reports if r["role"] == "reference"],
        "environment": runtime,
    }
    metadata["numeric_ranges"] = {
        name: [float(sets["train"][name].min()), float(sets["train"][name].max())]
        for name in NUMERIC
    }
    registry = Registry(artifacts / "registry")
    metadata = registry.publish(
        {"model": model, "quantiles": quantiles, "features": FEATURES}, metadata
    )
    promoted = registry.promote(metadata)
    metadata["promoted"] = promoted
    metadata["pipeline_seconds"] = round(time.perf_counter() - started, 2)
    (artifacts / "latest-training.json").write_text(json.dumps(metadata, indent=2))
    # Manda el registro local (lo que carga el servicio); MLflow refleja su decisión.
    client = MlflowClient()
    client.set_model_version_tag(
        MODEL_NAME, registered.version, "local_version", metadata["version"]
    )
    client.set_model_version_tag(
        MODEL_NAME, registered.version, "promoted", str(promoted).lower()
    )
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, "champion", registered.version)
    print(
        json.dumps(
            {
                "winner": winner["name"],
                "selection": selection,
                "promoted": promoted,
                "version": metadata["version"],
                "test": test_score,
                "coverage": metadata["test_coverage"],
            },
            indent=2,
        ),
        flush=True,
    )
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--extra-data")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    train(a.data, a.artifacts, a.extra_data, a.quick)
