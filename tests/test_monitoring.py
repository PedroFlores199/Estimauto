import json
from hashlib import sha256

import pytest

from monitoring.drift import assess, reference_data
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


def champion_trained_on(folder, name, version):
    content = (folder / name).read_bytes()
    return {
        "version": version,
        "drift_reference": {"file": name, "sha256": sha256(content).hexdigest()},
    }


def test_reference_follows_the_data_of_the_current_champion(tmp_path):
    generate(2000, 1).to_parquet(tmp_path / "train.parquet")
    generate(2000, 3, price_factor=1.2, offset=10**5).to_parquet(
        tmp_path / "market.parquet"
    )
    traffic = generate(2000, 2, price_factor=1.2, offset=10**6)
    initial = champion_trained_on(tmp_path, "train.parquet", "initial")
    retrained = champion_trained_on(tmp_path, "market.parquet", "retrained")

    reference, context = reference_data(tmp_path, initial)
    assert assess(reference, traffic, tmp_path / "a", context)["retraining_requested"]

    reference, context = reference_data(tmp_path, retrained)
    summary = assess(reference, traffic, tmp_path / "b", context)
    assert summary["retraining_requested"] is False
    assert summary["reference_file"] == "market.parquet"
    assert summary["reference_model_version"] == "retrained"


def test_reference_rejects_data_changed_after_training(tmp_path):
    generate(300, 1).to_parquet(tmp_path / "train.parquet")
    champion = champion_trained_on(tmp_path, "train.parquet", "initial")
    generate(300, 9).to_parquet(tmp_path / "train.parquet")
    with pytest.raises(ValueError):
        reference_data(tmp_path, champion)


def test_models_without_recorded_data_compare_with_the_initial_training(tmp_path):
    generate(300, 1).to_parquet(tmp_path / "train.parquet")
    reference, context = reference_data(tmp_path, {"version": "old"})
    assert len(reference) == 300
    assert context["reference_file"] == "train.parquet"
