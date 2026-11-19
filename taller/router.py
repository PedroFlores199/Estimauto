import os
import time
from contextlib import asynccontextmanager
from hashlib import sha256
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

CHAMPION = os.getenv("CHAMPION_URL", "http://champion:8000")
CHALLENGER = os.getenv("CHALLENGER_URL", "http://challenger:8000")
WEIGHT = int(os.getenv("CHALLENGER_PERCENT", "10"))
if not 0 <= WEIGHT <= 100:
    raise ValueError("El porcentaje debe estar entre cero y cien")
MAX_BODY_BYTES = 20000
# Cada intento contra un carril, también los que acaban en respaldo, para que el
# análisis del canary vea los fallos del challenger aunque el cliente no los vea.
ATTEMPTS = Counter(
    "taller_router_predictions",
    "Intentos de predicción por carril y resultado",
    ["lane", "outcome"],
)
ATTEMPT_SECONDS = Histogram(
    "taller_router_prediction_seconds",
    "Duración de cada intento de predicción por carril",
    ["lane"],
)


def lane(identifier, weight=WEIGHT):
    return (
        "challenger"
        if int(sha256(identifier.encode()).hexdigest()[:8], 16) % 100 < weight
        else "champion"
    )


async def limited_body(request, limit=MAX_BODY_BYTES):
    """Lee el cuerpo sin pasar del límite; devuelve None si lo supera."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return None
    return bytes(body)


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=10) as client:
        app.state.client = client
        yield


app = FastAPI(title="TallerMLOps traffic router", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "challenger_percent": WEIGHT}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    if path not in [
        "",
        "api/predict",
        "api/catalog",
        "api/model",
        "api/reports/market",
        "api/reports/evidently",
    ] and not path.startswith("static/"):
        return JSONResponse({"detail": "Ruta no disponible"}, status_code=404)
    request_id = request.headers.get("X-Request-ID", str(uuid4()))[:128]
    # Con X-Client-ID, el mismo cliente cae siempre en el mismo carril y ve la
    # ficha del modelo que le responde; sin él, se reparte por petición.
    client_id = request.headers.get("X-Client-ID")
    sticky = path == "api/predict" or (path == "api/model" and client_id)
    selected = lane((client_id or request_id)[:128]) if sticky else "champion"
    targets = (
        [selected, "champion", "champion"]
        if selected == "challenger"
        else ["champion", "champion"]
    )
    body = await limited_body(request)
    if body is None:
        return JSONResponse({"detail": "Solicitud demasiado grande"}, status_code=413)
    for target in targets:
        started = time.perf_counter()
        try:
            upstream = CHALLENGER if target == "challenger" else CHAMPION
            result = await request.app.state.client.request(
                request.method,
                upstream + "/" + path,
                params=request.query_params,
                content=body,
                headers={
                    "content-type": request.headers.get(
                        "content-type", "application/json"
                    )
                },
            )
            if path == "api/predict":
                ATTEMPTS.labels(target, f"{result.status_code // 100}xx").inc()
                ATTEMPT_SECONDS.labels(target).observe(time.perf_counter() - started)
            if result.status_code >= 500:
                continue
            return Response(
                result.content,
                status_code=result.status_code,
                headers={
                    "Content-Type": result.headers.get(
                        "content-type", "application/json"
                    ),
                    "X-Model-Lane": target,
                    "X-Request-ID": request_id,
                    "X-Canary-Fallback": str(target != selected).lower(),
                },
            )
        except httpx.HTTPError:
            if path == "api/predict":
                ATTEMPTS.labels(target, "error").inc()
            continue
    return JSONResponse(
        {"detail": "Servicio temporalmente no disponible"}, status_code=503
    )
