"""Check that experiment time limits reserve evaluation time and bound resource cost."""

import pytest

from competition.symbolic_regression.matrix_factorial_budget import budget_contract, equal_arm_seconds


def test_global_deadline_covers_two_workers_driver_and_shutdown_reserve():
    contract = budget_contract(
        100, {"gpu_hour_cost_h200": "4.99", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    )
    assert contract["max_wall_seconds"] > 5 * 3600
    assert contract["max_wall_seconds"] < 7 * 3600
    worst_case_hour = 2 * (4.99 + 16 * 0.0473 + 128 * 0.008) + 2 * 0.0473 + 8 * 0.008
    charge = contract["max_wall_seconds"] / 3600 * worst_case_hour
    assert charge * 1.15 + 5 <= 100


def test_equal_training_caps_leave_time_for_both_final_evaluations():
    allocation = equal_arm_seconds(20000, 12, 8192, 500)
    training_time = 2 * allocation["max_runtime_seconds_per_arm"]
    final_time = allocation["reserved_final_evaluation_seconds"]
    assert training_time > 3 * 3600
    assert training_time + final_time + allocation["reserved_shutdown_seconds"] <= 20000
    assert final_time >= 2 * 12 * 8 * 8192 / 400


def test_insufficient_time_is_rejected_before_either_training_arm_starts():
    with pytest.raises(ValueError, match="Insufficient budget"):
        equal_arm_seconds(2000, 12, 8192, 500)


def test_slow_measured_generation_is_not_assumed_to_be_faster():
    allocation = equal_arm_seconds(40000, 12, 8192, 100)
    assert allocation["conservative_generation_tokens_per_second"] == 75
    assert allocation["reserved_final_evaluation_seconds"] > 2 * 12 * 8 * 8192 / 100


def test_sequential_training_reserves_one_final_evaluation_within_original_budget():
    full = equal_arm_seconds(20000, 12, 8192, 500)
    sequential = equal_arm_seconds(20000, 12, 8192, 500, training_arms=1)
    assert sequential["training_arms"] == 1
    assert sequential["reserved_final_evaluation_seconds"] == full["reserved_final_evaluation_seconds"] / 2
    assert sequential["max_runtime_seconds_per_arm"] > full["max_runtime_seconds_per_arm"] * 2
    assert (
        sequential["max_runtime_seconds_per_arm"]
        + sequential["reserved_final_evaluation_seconds"]
        + sequential["reserved_shutdown_seconds"]
    ) <= 20000


@pytest.mark.parametrize("training_arms", [0, 3, -1, True, 1.0])
def test_unsupported_training_arm_count_is_rejected(training_arms):
    with pytest.raises(ValueError, match="one or two"):
        equal_arm_seconds(20000, 12, 8192, 500, training_arms=training_arms)


@pytest.mark.parametrize("dollars", [0, -1, float("nan"), float("inf"), 1000])
def test_invalid_budget_is_rejected(dollars):
    with pytest.raises(ValueError):
        budget_contract(
            dollars, {"gpu_hour_cost_h200": "4.99", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
        )
