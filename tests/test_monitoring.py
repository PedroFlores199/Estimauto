import json

import pytest

from monitoring.drift import assess
from pipelines.generate import generate


def test_drift_detects_parts_price_shift(tmp_path):
    summary = assess(
        generate(2000, 1), generate(2000, 2, price_factor=1.2, offset=10**6), tmp_path
    )
    assert summary["retraining_requested"] is True
    assert summary["ks_pvalue"] < 0.01
    assert summary["practical_mean_shift"] == pytest.approx(0.2, abs=0.02)
    saved = json.loads((tmp_path / "drift-summary.json").read_text())
    assert saved["retraining_requested"] is True
    assert (tmp_path / "evidently.html").exists()


def test_drift_ignores_samples_from_the_same_market(tmp_path):
    summary = assess(generate(2000, 1), generate(2000, 2, offset=10**6), tmp_path)
    assert summary["retraining_requested"] is False
    assert abs(summary["practical_mean_shift"]) < 0.1


def test_drift_rejects_samples_too_small_to_decide(tmp_path):
    with pytest.raises(ValueError):
        assess(generate(100, 1), generate(2000, 2), tmp_path)
