from datetime import UTC, datetime, timedelta

from pipelines.generate import generate
from taller.domain import FEATURES
from taller.prediction_log import PredictionLog

NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


def test_window_returns_only_recent_requests(tmp_path):
    log = PredictionLog(tmp_path)
    orders = generate(30, 5).to_dict("records")
    prediction = {"cost_eur": 300.0, "labor_hours": 2.0}
    log.extend(orders[:10], [prediction] * 10, "old", "api", NOW - timedelta(days=9))
    log.extend(orders[10:20], [prediction] * 10, "v1", "api", NOW - timedelta(days=2))
    log.extend(orders[20:], [prediction] * 10, "v1", "simulated", NOW)
    window = log.window(days=7, now=NOW)
    assert len(window) == 20
    assert set(window.model_version) == {"v1"}
    assert window.source.value_counts().to_dict() == {"api": 10, "simulated": 10}
    assert window[FEATURES].to_dict("records") == [
        {name: order[name] for name in FEATURES} for order in orders[10:]
    ]
    assert len(list(tmp_path.glob("predictions-*.jsonl"))) == 3


def test_empty_window_keeps_the_feature_columns(tmp_path):
    window = PredictionLog(tmp_path / "missing").window(now=NOW)
    assert window.empty
    assert set(FEATURES) <= set(window.columns)
