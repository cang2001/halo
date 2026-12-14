"""Conservative runtime bounds for two H200 workers and a CPU experiment driver."""

import math


def budget_contract(dollars: float, rates: dict) -> dict:
    if not math.isfinite(dollars) or not 25 <= dollars <= 500:
        raise ValueError("Experiment budget must be between 25 and 500 US dollars")
    keys = ("gpu_hour_cost_h200", "cpu_hour_cost", "mem_gib_hour_cost")
    prices = {key: float(rates[key]) for key in keys}
    if any(not math.isfinite(value) or value <= 0 for value in prices.values()):
        raise ValueError("Resource prices must be finite and positive")
    worker = prices[keys[0]] + 16 * prices[keys[1]] + 128 * prices[keys[2]]
    driver = 2 * prices[keys[1]] + 8 * prices[keys[2]]
    ceiling = 1.15 * (2 * worker + driver)
    return {
        "budget_dollars": dollars,
        "rates": prices,
        "h200_worker_hourly_estimate": worker,
        "cpu_driver_hourly_estimate": driver,
        "simultaneous_worker_limit": 2,
        "hourly_cost_ceiling_with_margin": ceiling,
        "compute_margin_fraction": 0.15,
        "storage_network_and_shutdown_reserve_dollars": 5.0,
        "max_wall_seconds": int((dollars - 5) / ceiling * 3600),
        "cpu_and_memory_limits_enforced": True,
        "billing_scope": "This factorial app only; earlier experiments and retained prior artifacts are excluded",
        "cost_interpretation": "Conservative resource-rate estimate, not a real-time Modal invoice",
    }


def equal_arm_seconds(
    remaining_seconds: float,
    final_tasks: int,
    max_tokens: int,
    measured_tokens_per_second: float,
    *,
    training_arms: int = 2,
) -> dict:
    if type(training_arms) is not int or training_arms not in (1, 2):
        raise ValueError("Training arm count must be one or two")
    if not all(
        math.isfinite(value) and value > 0
        for value in (remaining_seconds, final_tasks, max_tokens, measured_tokens_per_second)
    ):
        raise ValueError("Positive remaining time, task counts, token limits, and throughput are required")
    throughput = min(400.0, measured_tokens_per_second * 0.75)
    final_reserve = training_arms * (final_tasks * 8 * max_tokens / throughput + 180)
    shutdown_reserve = 300
    available = remaining_seconds - final_reserve - shutdown_reserve
    seconds = int(available // training_arms)
    if seconds < 1800:
        raise ValueError("Insufficient budget for the requested training arms and their reserved final evaluations")
    return {
        "max_runtime_seconds_per_arm": seconds,
        "remaining_seconds_at_allocation": remaining_seconds,
        "reserved_final_evaluation_seconds": final_reserve,
        "reserved_shutdown_seconds": shutdown_reserve,
        "conservative_generation_tokens_per_second": throughput,
        "identical_arm_runtime_caps": True,
        "training_arms": training_arms,
    }
