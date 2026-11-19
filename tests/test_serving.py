import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import taller.main as api
from taller.domain import FEATURES, REGIONS
from taller.predict import Estimator
from taller.prediction_log import PredictionLog
from taller.router import MAX_BODY_BYTES, lane, limited_body
from taller.router import app as router

REFERENCE = {
    "brand": "Seat",
    "model": "Ibiza",
    "year": 2018,
    "kilometers": 120000,
    "engine": "Gasolina",
    "repair": "Abolladura",
    "part": "Puerta",
    "severity": 2,
    "region": "Almería",
}


@pytest.fixture
def client(monkeypatch):
    folder = Path(__file__).resolve().parent.parent / "data/demo/registry"
    monkeypatch.setattr(api, "estimator", Estimator(folder))
    with TestClient(api.app) as client:
        yield client


def test_actual_model_contract_and_shap_additivity(client):
    response = client.post("/api/predict", json=REFERENCE)
    assert response.status_code == 200
    result = response.json()
    assert (
        result["cost_interval"]["lower"]
        <= result["cost_eur"]
        <= result["cost_interval"]["upper"]
    )
    assert (
        abs(
            result["base_cost_eur"] + result["explanation_all_sum"] - result["cost_eur"]
        )
        < 0.03
    )
    assert result["synthetic_training_data"]
    assert result["out_of_distribution"] == []
    assert all(
        item["feature"] in REFERENCE
        or item["feature"]
        in ["labor_rate_eur", "parts_price_index", "month", "symptom", "dtc"]
        for item in result["explanation"]
    )


def test_estimates_outside_observed_domain_are_flagged(client):
    response = client.post(
        "/api/predict", json={**REFERENCE, "year": 1990, "kilometers": 1400000}
    )
    assert response.status_code == 200
    result = response.json()
    assert {"year", "kilometers"} <= set(result["out_of_distribution"])
    assert not result["interval_applicable_to_observed_domain"]


def test_closed_catalog_and_ranges_are_enforced(client):
    for invalid in [
        {"model": "Inventado"},
        {"severity": 0},
        {"engine": "Vapor"},
        {"parts_price_index": 5},
    ]:
        assert (
            client.post("/api/predict", json={**REFERENCE, **invalid}).status_code
            == 422
        )


def test_canary_allocation_is_sticky_and_approximately_ten_percent():
    assignments = [lane(str(i)) for i in range(1000)]
    assert 70 <= assignments.count("challenger") <= 130
    assert assignments == [lane(str(i)) for i in range(1000)]


def test_canary_failure_falls_back_to_champion():
    identifier = next(str(i) for i in range(100) if lane(str(i)) == "challenger")
    calls = []

    class FakeClient:
        async def request(self, method, url, **kwargs):
            calls.append(url)
            return httpx.Response(
                503 if "challenger" in url else 200, json={"model_version": "champion"}
            )

    with TestClient(router) as client:
        router.state.client = FakeClient()
        response = client.post(
            "/api/predict", headers={"X-Request-ID": identifier}, json=REFERENCE
        )
    assert response.status_code == 200
    assert response.headers["X-Canary-Fallback"] == "true"
    assert response.headers["X-Model-Lane"] == "champion"
    assert len(calls) == 2


class RecordingClient:
    def __init__(self):
        self.calls = []

    async def request(self, method, url, **kwargs):
        self.calls.append(url)
        return httpx.Response(200, json={"model_version": "champion"})


def test_router_only_forwards_published_routes():
    upstream = RecordingClient()
    with TestClient(router) as client:
        router.state.client = upstream
        response = client.get("/api/admin")
    assert response.status_code == 404
    assert upstream.calls == []


def test_router_rejects_bodies_over_the_limit():
    upstream = RecordingClient()
    large = b"x" * (MAX_BODY_BYTES + 1)

    def chunks():
        for start in range(0, len(large), 4096):
            yield large[start : start + 4096]

    with TestClient(router) as client:
        router.state.client = upstream
        declared = client.post("/api/predict", content=large)
        streamed = client.post("/api/predict", content=chunks())
        allowed = client.post("/api/predict", json=REFERENCE)
    assert declared.status_code == 413
    assert streamed.status_code == 413
    assert "content-length" not in streamed.request.headers
    assert allowed.status_code == 200
    assert len(upstream.calls) == 1


class StreamingRequest:
    def __init__(self, headers, chunks):
        self.headers = headers
        self.chunks = chunks
        self.read = 0

    async def stream(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


def test_body_limit_stops_reading_as_soon_as_it_is_exceeded():
    declared = StreamingRequest({"content-length": str(10**9)}, [b"x"] * 10)
    assert asyncio.run(limited_body(declared)) is None
    assert declared.read == 0
    chunked = StreamingRequest({}, [b"x" * 4096] * 1000)
    assert asyncio.run(limited_body(chunked)) is None
    assert chunked.read == MAX_BODY_BYTES // 4096 + 1
    small = StreamingRequest({}, [b"{}"])
    assert asyncio.run(limited_body(small)) == b"{}"


def test_api_records_each_prediction_for_drift_monitoring(
    client, monkeypatch, tmp_path
):
    log = PredictionLog(tmp_path)
    monkeypatch.setattr(api, "prediction_log", log)
    result = client.post("/api/predict", json=REFERENCE).json()
    window = log.window()
    assert len(window) == 1
    row = window.iloc[0]
    assert row.model_version == result["model_version"]
    assert row.source == "api"
    sent = {name: value for name, value in REFERENCE.items() if name in FEATURES}
    assert {name: row[name] for name in sent} == sent
    assert row.labor_rate_eur == REGIONS[REFERENCE["region"]]
    assert row.parts_price_index == 1.0


def test_api_metrics_are_labelled_with_the_model_version(client):
    version = client.post("/api/predict", json=REFERENCE).json()["model_version"]
    text = client.get("/metrics").text
    assert f'taller_predictions_total{{model_version="{version}"}}' in text
