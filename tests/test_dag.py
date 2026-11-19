"""Comprueba el cableado del DAG sin instalar Airflow: se sustituyen sus clases
por otras mínimas que solo recuerdan las tareas y sus dependencias."""

import importlib.util
import json
import sys
import types
from itertools import pairwise
from pathlib import Path

import pytest

from pipelines.airflow_tasks import ACTIONS

DAG_FILE = Path(__file__).resolve().parent.parent / "airflow/dags/taller_lifecycle.py"


CREATED = {}


class Task:
    def __init__(self, task_id, **kwargs):
        self.task_id = task_id
        self.kwargs = kwargs
        self.downstream = set()
        CREATED[task_id] = self

    def __rshift__(self, other):
        for target in other if isinstance(other, list) else [other]:
            self.downstream.add(target.task_id)
        return other

    def __rrshift__(self, sources):
        for source in sources:
            source.downstream.add(self.task_id)
        return self


class DAG:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def dag(monkeypatch):
    CREATED.clear()
    modules = {
        "airflow": types.ModuleType("airflow"),
        "airflow.sdk": types.SimpleNamespace(DAG=DAG, Param=lambda *a, **k: (a, k)),
        "airflow.providers.standard.operators.bash": types.SimpleNamespace(
            BashOperator=Task
        ),
        "airflow.providers.standard.operators.empty": types.SimpleNamespace(
            EmptyOperator=Task
        ),
        "airflow.providers.standard.operators.python": types.SimpleNamespace(
            BranchPythonOperator=Task
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("taller_lifecycle", DAG_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dag_runs_the_lifecycle_in_order(dag):
    tasks = CREATED
    order = [
        "prepare_orders",
        "ensure_baseline_model",
        "simulate_week_of_requests",
        "detect_drift",
        "decide_retraining",
    ]
    for source, target in pairwise(order):
        assert tasks[source].downstream == {target}
    assert tasks["decide_retraining"].downstream == {
        "retrain_and_gate",
        "skip_retraining",
    }
    assert tasks["retrain_and_gate"].downstream == {"record_result"}
    assert tasks["skip_retraining"].downstream == {"record_result"}
    assert dag.dag.kwargs["is_paused_upon_creation"] is True


def test_every_command_is_an_action_with_the_dag_scenario(dag):
    commands = [t for t in CREATED.values() if "bash_command" in t.kwargs]
    assert len(commands) == 6
    for task in commands:
        assert task.kwargs["bash_command"].split()[3] in ACTIONS
        assert task.kwargs["env"]["PRICE_FACTOR"] == "{{ params.price_factor }}"


def test_branch_follows_the_drift_summary(dag, tmp_path, monkeypatch):
    summary = tmp_path / "drift-summary.json"
    monkeypatch.setattr(dag, "Path", lambda _: summary)
    branches = CREATED["decide_retraining"].downstream
    for requested in [True, False]:
        summary.write_text(json.dumps({"retraining_requested": requested}))
        assert dag.choose_path() in branches
    summary.write_text(json.dumps({"retraining_requested": True}))
    assert dag.choose_path() == "retrain_and_gate"
