import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

import pandas as pd

from .domain import FEATURES


def _native(value):
    return value.item() if hasattr(value, "item") else str(value)


class PredictionLog:
    """Peticiones atendidas, un fichero JSONL por día (UTC).

    La API añade cada estimación con sus características, el resultado, la
    versión del modelo y la hora; la tarea de deriva lee la ventana reciente.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = Lock()

    def path(self, day):
        return self.folder / f"predictions-{day:%Y-%m-%d}.jsonl"

    def append(self, features, prediction, model_version, source="api", at=None):
        self.extend([features], [prediction], model_version, source, at)

    def extend(self, rows, predictions, model_version, source, at=None):
        at = at or datetime.now(UTC)
        lines = "".join(
            json.dumps(
                {
                    "at": at.isoformat(),
                    "source": source,
                    "model_version": model_version,
                    "features": {name: row[name] for name in FEATURES},
                    "prediction": prediction,
                },
                ensure_ascii=False,
                default=_native,
            )
            + "\n"
            for row, prediction in zip(rows, predictions, strict=True)
        )
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            with self.path(at).open("a", encoding="utf-8") as file:
                file.write(lines)

    def window(self, days=7, now=None):
        """Características de las peticiones de los últimos `days` días."""
        now = now or datetime.now(UTC)
        start = now - timedelta(days=days)
        records = []
        day = start.date()
        while day <= now.date():
            path = self.path(day)
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    if start <= datetime.fromisoformat(record["at"]) <= now:
                        records.append(record)
            day += timedelta(days=1)
        frame = pd.DataFrame([r["features"] for r in records], columns=FEATURES)
        for column in ["at", "source", "model_version"]:
            frame[column] = [r[column] for r in records]
        return frame
