import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import generate_latest

from taller.canary import decide, lane_stats, p95
from taller.router import app as router
from taller.router import lane


def stats(requests=2000, error_rate=0.0, p95_seconds=0.05):
    return {"requests": requests, "error_rate": error_rate, "p95_seconds": p95_seconds}


@pytest.mark.parametrize(
    ("challenger", "percent", "action", "following"),
    [
        (stats(requests=300), 10, "wait", 10),
        (stats(error_rate=0.02), 10, "rollback", 0),
        (stats(p95_seconds=0.07), 50, "rollback", 0),
        (stats(p95_seconds=0.055), 10, "increase", 50),
        (stats(), 50, "promote", 100),
    ],
)
def test_canary_decision_follows_the_written_criterion(
    challenger, percent, action, following
):
    decision = decide({"champion": stats(), "challenger": challenger}, percent)
    assert (decision["action"], decision["percent"]) == (action, following)


def test_p95_interpolates_inside_the_histogram_bucket():
    buckets = {0.1: 50.0, 0.2: 90.0, 0.5: 100.0, float("inf"): 100.0}
    assert p95(buckets, 100) == pytest.approx(0.2 + 0.3 * 0.5)
    assert p95({}, 0) is None


class FailingChallenger:
    def __init__(self):
        self.urls = []

    async def request(self, method, url, **kwargs):
        self.urls.append(url)
        if "challenger" in url:
            return httpx.Response(503)
        return httpx.Response(200, json={"model_version": "champion"})


def test_router_metrics_reveal_challenger_failures_hidden_by_the_fallback():
    upstream = FailingChallenger()
    with TestClient(router) as client:
        router.state.client = upstream
        for index in range(200):
            response = client.post(
                "/api/predict", headers={"X-Request-ID": f"m-{index}"}, json={}
            )
            assert response.status_code == 200
        text = client.get("/metrics").text
    lanes = lane_stats(text)
    assert lanes["challenger"]["error_rate"] == 1.0
    assert lanes["champion"]["error_rate"] == 0.0
    assert lanes["challenger"]["p95_seconds"] is not None
    decision = decide(lanes, 10, min_requests=1)
    assert decision["action"] == "rollback"


def test_client_id_keeps_each_client_on_one_lane():
    client_id = next(
        f"client-{i}" for i in range(100) if lane(f"client-{i}") == "challenger"
    )
    upstream = FailingChallenger()
    with TestClient(router) as client:
        router.state.client = upstream
        for index in range(20):
            client.post(
                "/api/predict",
                headers={"X-Client-ID": client_id, "X-Request-ID": str(index)},
                json={},
            )
        model = client.get("/api/model", headers={"X-Client-ID": client_id})
    predict_calls = [url for url in upstream.urls if url.endswith("/api/predict")]
    assert sum("challenger" in url for url in predict_calls) == 20
    # La ficha del modelo se pide primero al carril del cliente.
    assert upstream.urls[-2:] == [
        "http://challenger:8000/api/model",
        "http://champion:8000/api/model",
    ]
    assert model.headers["X-Model-Lane"] == "champion"
    assert model.headers["X-Canary-Fallback"] == "true"
    assert "taller_router_predictions_total" in generate_latest().decode()
