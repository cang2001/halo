"""Verify one combined allowance and independent stop guards without cloud requests."""

import json
import threading
from copy import deepcopy

import pytest

from competition.symbolic_regression.real_data_budget import (
    CombinedDeadlineGuard,
    build_combined_budget,
    cost_upper_bound,
    guard_launch,
)


@pytest.fixture
def launch():
    return {
        "app_id": "ap-Training", "run_id": "training-run", "workspace_name": "pilancilab",
        "created_at_unix": 10000, "deadline_unix": 20282,
        "budget_contract": {
            "budget_dollars": 50,
            "storage_network_and_shutdown_reserve_dollars": 5,
            "hourly_cost_ceiling_with_margin": 15.75523,
            "h200_worker_hourly_estimate": 6.7708,
            "cpu_driver_hourly_estimate": 0.1586,
            "compute_margin_fraction": 0.15,
        },
    }


def ledger_for(launch, **changes):
    return build_combined_budget(
        launch, evaluation_app_id="ap-Evaluation", evaluation_run_id="evaluation-run",
        **{"evaluation_started_at_unix": 13600, **changes},
    )


def test_combined_cap_uses_one_reserve_and_shortens_existing_deadline_without_mutation(launch):
    original = deepcopy(launch)
    ledger = ledger_for(launch)
    training, evaluation = ledger["jobs"]["original"], ledger["jobs"]["evaluation"]
    assert launch == original
    assert training["deadline_unix"] == 18454 < launch["deadline_unix"]
    assert evaluation["max_wall_seconds"] == 3614
    assert evaluation["hourly_cost_ceiling_with_margin"] == pytest.approx(7.96881)
    assert ledger["unallocated_dollars"] == 0
    assert training["compute_budget_dollars"] + evaluation["compute_budget_dollars"] == 45
    assert ledger["storage_network_and_shutdown_reserve_dollars"] == 5
    for job in ledger["jobs"].values():
        compute = (job["deadline_unix"] - job["started_at_unix"]) * job["hourly_cost_ceiling_with_margin"] / 3600
        assert compute <= job["compute_budget_dollars"]
    assert guard_launch(ledger, "original") == {
        "app_id": "ap-Training", "run_id": "training-run", "deadline_unix": 18454,
    }


def test_reallocation_never_extends_an_already_earlier_original_deadline(launch):
    launch["deadline_unix"] = 15000
    assert ledger_for(launch)["jobs"]["original"]["deadline_unix"] == 15000


@pytest.mark.parametrize("changes", [
    {"original_compute_dollars": 38},
    {"evaluation_compute_dollars": 9},
    {"total_dollars": 51},
    {"prior_evaluation_compute_dollars": 1},
    {"evaluation_compute_dollars": float("nan")},
    {"prior_evaluation_compute_dollars": -1},
])
def test_invalid_or_overallocated_combined_budget_is_refused(launch, changes):
    with pytest.raises(ValueError):
        ledger_for(launch, **changes)


def test_follow_on_evaluation_debits_prior_compute_without_reserving_another_five_dollars(launch):
    ledger = ledger_for(
        launch, evaluation_started_at_unix=19000, evaluation_compute_dollars=5,
        prior_evaluation_compute_dollars=3, original_stopped_at_unix=18000,
    )
    assert ledger["prior_evaluation_compute_dollars"] == 3
    assert ledger["jobs"]["evaluation"]["compute_budget_dollars"] == 5
    evaluation = ledger["jobs"]["evaluation"]
    report = cost_upper_bound(
        ledger, evaluation["deadline_unix"] + 1000,
        stopped_at_unix={"evaluation": evaluation["deadline_unix"]},
    )
    assert report["total_dollars_with_reserve"] <= 50
    assert report["shared_reserve_dollars"] == 5
    assert report["total_dollars_with_reserve"] == pytest.approx(
        sum(report["compute_dollars_by_scope"].values()) + 3 + 5
    )


def test_reallocating_after_training_cap_requires_a_verified_timely_stop(launch):
    with pytest.raises(ValueError, match="verify its stop"):
        ledger_for(launch, evaluation_started_at_unix=19000)
    with pytest.raises(ValueError, match="Verified original stop"):
        ledger_for(launch, evaluation_started_at_unix=19000, original_stopped_at_unix=18500)


def test_a_deadline_does_not_falsely_freeze_cost_when_stop_failed(launch):
    ledger = ledger_for(launch)
    report = cost_upper_bound(ledger, 23000)
    assert report["compute_dollars_by_scope"]["original"] > 37
    assert report["compute_dollars_by_scope"]["evaluation"] > 8
    assert report["remaining_dollars_after_reserve"] < 0
    stopped = {scope: job["deadline_unix"] for scope, job in ledger["jobs"].items()}
    bounded = cost_upper_bound(ledger, 23000, stopped_at_unix=stopped)
    assert bounded["total_dollars_with_reserve"] <= 50


def test_independent_guards_stop_exact_apps_and_keep_receipts_separate(tmp_path, launch):
    ledger = ledger_for(launch)
    original_waiting, evaluation_stopped, release_original = threading.Event(), threading.Event(), threading.Event()
    stopped = []

    def stop(app):
        if app == "ap-Training":
            original_waiting.set()
            assert release_original.wait(3)
        else:
            evaluation_stopped.set()
        stopped.append(app)
        return {"returncode": 0}

    guard = CombinedDeadlineGuard(tmp_path, ledger, stop, clock=lambda: 23000)
    guard.start()
    try:
        assert original_waiting.wait(1)
        assert evaluation_stopped.wait(1), "A blocked training stop must not block the evaluation guard"
    finally:
        release_original.set()
        guard.join(timeout=2)
    assert sorted(stopped) == ["ap-Evaluation", "ap-Training"]
    for scope, job in ledger["jobs"].items():
        receipt = json.loads((tmp_path / scope / "budget_stop.json").read_text())
        assert receipt["app_id"] == job["app_id"]
        assert receipt["deadline_unix"] == job["deadline_unix"]
        assert receipt["status"] == "stopped"
    assert not (tmp_path / "launch.json").exists()
