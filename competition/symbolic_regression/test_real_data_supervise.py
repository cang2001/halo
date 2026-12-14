"""An already-stopped app must finish its guard without hiding genuine CLI failures."""

import subprocess
from unittest.mock import Mock

import pytest

from competition.symbolic_regression.matrix_factorial_collect import DeadlineGuard
from competition.symbolic_regression.real_data_supervise import stop_app

STOPPED = "App is already stopped. (Finished at 2026-12-13 07:06:49-08:00).\n"


@pytest.mark.parametrize("message", [
    STOPPED, "App is already stopped. (Stopped at 2026-12-13 10:57:52-08:00 by 'sykim777').\n",
])
def test_already_stopped_finishes_guard_and_preserves_cli_receipt(monkeypatch, tmp_path, message):
    runner = Mock(return_value=subprocess.CompletedProcess([], 1, "", message))
    monkeypatch.setattr(subprocess, "run", runner)
    guard = DeadlineGuard(
        tmp_path, {"app_id": "ap-Example", "run_id": "example", "deadline_unix": 0},
        lambda app_id: stop_app("modal", app_id),
    )
    guard.thread.start()
    guard.thread.join(timeout=3)
    assert not guard.thread.is_alive()
    assert guard.stopped
    record = guard.stop_recorded("repeat")
    assert record["status"] == "stopped"
    assert len(record["attempts"]) == 1
    assert record["attempts"][0]["cli_returncode"] == 1
    assert record["attempts"][0]["stderr"] == message
    runner.assert_called_once_with(
        ["modal", "app", "stop", "--profile", "pilancilab", "--yes", "ap-Example"],
        capture_output=True, text=True, timeout=60, check=False,
    )


@pytest.mark.parametrize(("code", "stderr"), [
    (1, "Permission denied"), (2, STOPPED), (1, STOPPED + "Additional failure"),
    (1, "App is already stopped."),
])
def test_other_cli_failures_remain_failures(monkeypatch, tmp_path, code, stderr):
    runner = Mock(return_value=subprocess.CompletedProcess([], code, "", stderr))
    monkeypatch.setattr(subprocess, "run", runner)
    guard = DeadlineGuard(
        tmp_path, {"app_id": "ap-Example", "run_id": "example", "deadline_unix": 0},
        lambda app_id: stop_app("modal", app_id),
    )
    record = guard.stop_recorded("test")
    assert record["status"] == "stop_failed"
    assert not guard.stopped
    assert runner.call_count == 3
    assert all(attempt["returncode"] == code for attempt in record["attempts"])
