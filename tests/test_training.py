import numpy as np
import pytest

from pipelines.train import metrics


def test_metrics_report_r2_and_relative_error():
    actual = np.array([[100.0, 1.0], [200.0, 2.0], [300.0, 3.0]])
    prediction = np.array([[110.0, 1.0], [190.0, 2.5], [300.0, 3.0]])
    score = metrics(actual, prediction)
    assert score["cost_mae"] == pytest.approx(20 / 3)
    assert score["cost_rmse"] == pytest.approx((200 / 3) ** 0.5)
    assert score["cost_r2"] == pytest.approx(1 - 200 / 20000)
    assert score["cost_mape"] == pytest.approx((0.1 + 0.05) / 3)
    assert score["hours_mae"] == pytest.approx(0.5 / 3)
