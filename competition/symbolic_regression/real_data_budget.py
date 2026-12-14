"""Share one spending allowance between the existing training app and real-data evaluation."""

import math
import re
import time
from decimal import Decimal
from pathlib import Path

from competition.symbolic_regression.matrix_factorial_collect import DeadlineGuard


def _positive(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _wall_seconds(dollars: float, hourly_rate: float) -> int:
    return int(Decimal(str(dollars)) * 3600 / Decimal(str(hourly_rate)))


def build_combined_budget(
    original_launch: dict,
    *,
    evaluation_app_id: str,
    evaluation_run_id: str,
    evaluation_started_at_unix: float,
    total_dollars: float = 50,
    original_compute_dollars: float = 37,
    evaluation_compute_dollars: float = 8,
    prior_evaluation_compute_dollars: float = 0,
    original_stopped_at_unix: float | None = None,
) -> dict:
    """Freeze earlier training and evaluation deadlines without changing the original launch."""
    contract = original_launch["budget_contract"]
    total = _positive(total_dollars, "Combined allowance")
    original_limit = _positive(original_compute_dollars, "Original compute allowance")
    evaluation_limit = _positive(evaluation_compute_dollars, "Evaluation compute allowance")
    prior = prior_evaluation_compute_dollars
    if type(prior) not in (int, float) or not math.isfinite(prior) or prior < 0:
        raise ValueError("Prior evaluation compute cost must be finite and nonnegative")
    reserve = _positive(contract["storage_network_and_shutdown_reserve_dollars"], "Shared reserve")
    if total > _positive(contract["budget_dollars"], "Original authorized allowance"):
        raise ValueError("Combined allowance exceeds the original authorization")
    allocations = (original_limit, evaluation_limit, prior, reserve)
    if sum(Decimal(str(value)) for value in allocations) > Decimal(str(total)):
        raise ValueError("Compute allocations plus the single shared reserve exceed the combined allowance")
    original_start = _positive(original_launch["created_at_unix"], "Original start")
    original_deadline = _positive(original_launch["deadline_unix"], "Original deadline")
    evaluation_start = _positive(evaluation_started_at_unix, "Evaluation start")
    if original_deadline <= original_start or evaluation_start < original_start:
        raise ValueError("App start times and original deadline are inconsistent")
    original_app = original_launch["app_id"]
    for app_id in (original_app, evaluation_app_id):
        if not isinstance(app_id, str) or not re.fullmatch(r"ap-[A-Za-z0-9]+", app_id):
            raise ValueError("Each budget scope must identify an exact Modal app")
    if evaluation_app_id == original_app:
        raise ValueError("Training and evaluation must identify distinct apps")
    for run_id in (original_launch["run_id"], evaluation_run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Each budget scope must identify an exact run")
    original_rate = _positive(contract["hourly_cost_ceiling_with_margin"], "Original hourly ceiling")
    worker_rate = _positive(contract["h200_worker_hourly_estimate"], "H200 worker hourly rate")
    driver_rate = _positive(contract["cpu_driver_hourly_estimate"], "CPU driver hourly rate")
    margin = contract["compute_margin_fraction"]
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
        raise ValueError("Compute margin must be finite and nonnegative")
    evaluation_rate = (worker_rate + driver_rate) * (1 + margin)
    earlier_deadline = min(original_deadline, original_start + _wall_seconds(original_limit, original_rate))
    if original_stopped_at_unix is not None:
        original_stop = _positive(original_stopped_at_unix, "Verified original stop time")
        if not original_start <= original_stop <= min(earlier_deadline, evaluation_start):
            raise ValueError("Verified original stop must precede its reduced deadline and evaluation start")
    elif evaluation_start > earlier_deadline:
        raise ValueError("The original app may already exceed its reduced allowance; verify its stop before reallocating")
    evaluation_seconds = _wall_seconds(evaluation_limit, evaluation_rate)
    return {
        "budget_dollars": total,
        "workspace_name": original_launch["workspace_name"],
        "storage_network_and_shutdown_reserve_dollars": reserve,
        "prior_evaluation_compute_dollars": prior,
        "unallocated_dollars": float(
            Decimal(str(total)) - sum(Decimal(str(value)) for value in allocations)
        ),
        "created_at_unix": evaluation_start,
        "cost_interpretation": "Conservative resource-rate ceiling, not a Modal invoice or provider spending limit",
        "evaluation_resources": {
            "h200_workers": 1, "worker_cpu": 16, "worker_memory_gib": 128,
            "cpu_drivers": 1, "driver_cpu": 2, "driver_memory_gib": 8,
            "compute_margin_fraction": margin,
        },
        "jobs": {
            "original": {
                "app_id": original_app, "run_id": original_launch["run_id"],
                "started_at_unix": original_start, "deadline_unix": earlier_deadline,
                "original_deadline_unix": original_deadline,
                "compute_budget_dollars": original_limit, "hourly_cost_ceiling_with_margin": original_rate,
                "stopped_at_unix": original_stopped_at_unix,
            },
            "evaluation": {
                "app_id": evaluation_app_id, "run_id": evaluation_run_id,
                "started_at_unix": evaluation_start, "deadline_unix": evaluation_start + evaluation_seconds,
                "max_wall_seconds": evaluation_seconds,
                "compute_budget_dollars": evaluation_limit, "hourly_cost_ceiling_with_margin": evaluation_rate,
            },
        },
    }


def guard_launch(ledger: dict, scope: str) -> dict:
    """Adapt a ledger scope to the existing independent app deadline guard."""
    job = ledger["jobs"][scope]
    return {key: job[key] for key in ("app_id", "run_id", "deadline_unix")}


def cost_upper_bound(ledger: dict, at_unix: float, *, stopped_at_unix: dict[str, float] | None = None) -> dict:
    """Count elapsed resource ceilings; a deadline alone is never proof that an app stopped."""
    _positive(at_unix, "Observation time")
    stopped = stopped_at_unix or {}
    if set(stopped) - ledger["jobs"].keys():
        raise ValueError("Stop receipt names an unknown budget scope")
    costs = {}
    for scope, job in ledger["jobs"].items():
        end = at_unix
        observed_stop = stopped.get(scope, job.get("stopped_at_unix"))
        if observed_stop is not None:
            stop = _positive(observed_stop, "Verified stop time")
            if stop < job["started_at_unix"]:
                raise ValueError("Verified stop predates the app start")
            end = min(end, stop)
        costs[scope] = max(0, end - job["started_at_unix"]) * job["hourly_cost_ceiling_with_margin"] / 3600
    total = (
        sum(costs.values()) + ledger["prior_evaluation_compute_dollars"]
        + ledger["storage_network_and_shutdown_reserve_dollars"]
    )
    return {
        "compute_dollars_by_scope": costs,
        "prior_evaluation_compute_dollars": ledger["prior_evaluation_compute_dollars"],
        "shared_reserve_dollars": ledger["storage_network_and_shutdown_reserve_dollars"],
        "total_dollars_with_reserve": total,
        "remaining_dollars_after_reserve": ledger["budget_dollars"] - total,
    }


class CombinedDeadlineGuard:
    """Supervise both recorded apps with independent stop threads and separate receipts."""

    def __init__(self, run_dir: Path, ledger: dict, stop, *, clock=time.time):
        self.guards = {}
        for scope in ("original", "evaluation"):
            directory = Path(run_dir) / scope
            directory.mkdir(parents=True, exist_ok=True)
            self.guards[scope] = DeadlineGuard(directory, guard_launch(ledger, scope), stop, clock=clock)

    def start(self) -> None:
        for guard in self.guards.values():
            guard.thread.start()

    def stop_recorded(self, scope: str, reason: str) -> dict:
        return self.guards[scope].stop_recorded(reason)

    def join(self, timeout: float | None = None) -> None:
        for guard in self.guards.values():
            guard.thread.join(timeout=timeout)
