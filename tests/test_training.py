import numpy as np
import pytest

from pipelines.generate import generate
from pipelines.references import GroupMedianRegressor
from pipelines.train import metrics, select
from taller.domain import FEATURES, TARGETS


def test_metrics_report_r2_and_relative_error():
    actual = np.array([[100.0, 1.0], [200.0, 2.0], [300.0, 3.0]])
    prediction = np.array([[110.0, 1.0], [190.0, 2.5], [300.0, 3.0]])
    score = metrics(actual, prediction)
    assert score["cost_mae"] == pytest.approx(20 / 3)
    assert score["cost_rmse"] == pytest.approx((200 / 3) ** 0.5)
    assert score["cost_r2"] == pytest.approx(1 - 200 / 20000)
    assert score["cost_mape"] == pytest.approx((0.1 + 0.05) / 3)
    assert score["hours_mae"] == pytest.approx(0.5 / 3)


def test_group_median_reference_uses_matching_orders_and_falls_back():
    frame = generate(400, 3)
    reference = GroupMedianRegressor().fit(frame[FEATURES], frame[TARGETS].to_numpy())
    first = frame.iloc[[0]]
    same = frame[
        (frame.repair == first.repair.item())
        & (frame.brand == first.brand.item())
        & (frame.part == first.part.item())
        & (frame.severity == first.severity.item())
    ]
    assert reference.predict(first[FEATURES])[0, 0] == pytest.approx(
        same.cost_eur.median()
    )
    unseen = first.assign(brand="Desconocida")
    assert np.allclose(
        reference.predict(unseen[FEATURES])[0], frame[TARGETS].median().to_numpy()
    )


def report(name, mae, std, size, role="candidate"):
    return {
        "name": name,
        "role": role,
        "cost_mae": mae,
        "cv_cost_mae_std": std,
        "size_bytes": size,
    }


def test_selection_breaks_ties_within_noise_with_the_smaller_model():
    reports = [
        report("median", 200.0, 3.0, 1, role="reference"),
        report("random_forest", 31.9, 0.4, 9000),
        report("xgboost", 24.34, 0.3, 500),
        report("lightgbm", 24.20, 0.3, 700),
    ]
    winner, selection = select(reports)
    assert winner["name"] == "xgboost"
    assert selection["best_validation"] == "lightgbm"
    assert selection["tied"] == ["xgboost", "lightgbm"]


def test_selection_keeps_the_best_when_the_gap_exceeds_the_noise():
    reports = [
        report("xgboost", 25.0, 0.3, 500),
        report("lightgbm", 24.2, 0.3, 700),
    ]
    winner, selection = select(reports)
    assert winner["name"] == "lightgbm"
    assert selection["tied"] == ["lightgbm"]
