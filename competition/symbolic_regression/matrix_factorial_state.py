"""Persist factorial stages and reconnect their existing child calls after interruption."""

import hashlib
import json
import math
import re
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from competition.symbolic_regression.generate_thinking_vllm import atomic_json, file_sha256


def payload_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_training_result(result: dict, cell: str) -> None:
    if not isinstance(result, dict) or result.get("cell") != cell or type(result.get("completed")) is not bool:
        raise ValueError("Training child returned an invalid result identity")


def recover_training_arm(root: Path, config: dict) -> dict | None:
    """Return a recorded child outcome, or refuse untested restart of existing optimizer state."""
    saved_config = root / "training_config.json"
    if not saved_config.exists():
        return None
    recorded = json.loads(saved_config.read_text())
    if any(recorded.get(key) != value for key, value in config.items()):
        raise ValueError("Existing training state belongs to a different configuration")
    for name in ("training_result.json", "arm_failure.json"):
        path = root / name
        if path.exists():
            result = json.loads(path.read_text())
            validate_training_result(result, config["cell"])
            if result["completed"] and any(result.get(key) != config[key] for key in ("model", "revision")):
                raise ValueError("Saved trained result belongs to a different model revision")
            return result
    interruption = root / "training_interruption.json"
    return {
        "completed": False, "cell": config["cell"], "stop_reason": "interrupted_training_resume_unsupported",
        "error": "Training was interrupted without a terminal result; exact remote-rollout resume is unsupported",
        "interruption": json.loads(interruption.read_text()) if interruption.exists() else None,
    }


def publish_evaluation(directory: Path, score: Callable) -> dict:
    """Publish a complete score without reusing an interrupted scorer's output directory."""
    staging = directory / ".scoring"
    staging.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=staging))
    summary = score(attempt)
    for name in ("selections.json", "summary.json"):
        (attempt / name).replace(directory / name)
    attempt.rmdir()
    return summary


class ExperimentState:
    """Bind replayable stages to one immutable launch and its original deadline."""

    def __init__(self, root: Path, payload: dict, commit: Callable[[], None], *, clock=time.time):
        self.root, self.payload, self.commit, self.clock = root, payload, commit, clock
        root.mkdir(parents=True, exist_ok=True)
        launch = root / "launch.json"
        if launch.exists():
            if json.loads(launch.read_text()) != payload:
                raise ValueError("Existing experiment has a different frozen launch manifest")
        else:
            atomic_json(launch, payload)
            atomic_json(root / "budget.json", payload["budget_contract"])
            commit()
        result = root / "result.json"
        self.result = json.loads(result.read_text()) if result.exists() else {
            "completed": False, "cells": {}, "training": {}, "preflight": {}, "convergence_claim": False,
        }
        self.result["budget_contract"] = payload["budget_contract"]

    def terminal_returncode(self) -> int | None:
        path = self.root / "status.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        if status.get("terminal") is not True:
            return None
        returncode = status.get("returncode")
        if type(returncode) is not int or returncode not in (0, 1):
            raise ValueError("Saved terminal experiment has no valid return code")
        if status.get("result_sha256") != file_sha256(self.root / "result.json"):
            raise ValueError("Saved terminal result differs from its completion record")
        if (returncode == 0) != (self.result.get("completed") is True):
            raise ValueError("Saved terminal result contradicts its completion record")
        return returncode

    def require_time(self, reserve: float = 180) -> None:
        if self.clock() >= self.payload["deadline_unix"] - reserve:
            raise TimeoutError("Original experiment deadline reached before starting more work")

    def evaluate(self, stage: str, cell: str, request: dict, compute: Callable) -> tuple[dict, float]:
        directory = self.root / ("preflight" if stage == "preflight" else "evaluations") / cell
        directory.mkdir(parents=True, exist_ok=True)
        request_path, receipt_path = directory / "request.json", directory / "evaluation_receipt.json"
        digest = payload_sha256(request)
        if request_path.exists() and json.loads(request_path.read_text()) != request:
            raise ValueError("Existing evaluation belongs to a different frozen request")
        cached = receipt_path.exists()
        if cached:
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("request_sha256") != digest:
                raise ValueError("Saved evaluation receipt belongs to a different request")
            if receipt.get("summary_sha256") != file_sha256(directory / "summary.json"):
                raise ValueError("Saved evaluation summary differs from its receipt")
            summary = json.loads((directory / "summary.json").read_text())
            speed = receipt["tokens_per_second"]
        else:
            self.require_time()
            atomic_json(request_path, request)
            self.commit()
            summary, speed = compute(directory)
        if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Evaluation throughput must be finite and positive")
        if not cached:
            atomic_json(directory / "summary.json", summary)
            atomic_json(receipt_path, {
                "request_sha256": digest,
                "summary_sha256": file_sha256(directory / "summary.json"),
                "tokens_per_second": speed,
            })
        self.result["preflight" if stage == "preflight" else "cells"][cell] = summary
        self.save_result()
        return summary, speed

    def allocate(self, compute: Callable[[], dict]) -> dict:
        path = self.root / "allocation.json"
        if path.exists():
            return json.loads(path.read_text())
        self.require_time()
        allocation = compute()
        atomic_json(path, allocation)
        self.commit()
        return allocation

    def train(self, cell: str, config: dict, spawn: Callable, reconnect: Callable, reload: Callable) -> dict:
        directory = self.root / "training" / cell
        directory.mkdir(parents=True, exist_ok=True)
        call_path, result_path = directory / "call.json", directory / "call_result.json"
        identity = {
            "run_id": self.payload["run_id"], "app_id": self.payload["app_id"], "cell": cell,
            "config_sha256": payload_sha256(config),
        }
        if call_path.exists():
            record = json.loads(call_path.read_text())
            if any(record.get(key) != value for key, value in identity.items()):
                raise ValueError("Existing child call belongs to a different training configuration")
            call_id = record.get("call_id")
            if record.get("phase") != "submitted" or not isinstance(call_id, str) or not re.fullmatch(
                r"fc-[A-Za-z0-9]+", call_id
            ):
                raise RuntimeError("Child submission outcome is unknown; recover its call ID before proceeding")
            if result_path.exists():
                receipt = json.loads(result_path.read_text())
                if any(receipt.get(key) != value for key, value in {**identity, "call_id": call_id}.items()):
                    raise ValueError("Saved training result belongs to a different child call")
                result = receipt["result"]
                validate_training_result(result, cell)
                self.result["training"][cell] = result
                self.save_result()
                return result
            call = reconnect(call_id)
        else:
            if (directory / "training_config.json").exists():
                raise RuntimeError("Existing training state has no recorded child call; refusing to restart it")
            self.require_time()
            record = {**identity, "phase": "submitting", "submitted_at_unix": self.clock()}
            atomic_json(call_path, record)
            self.commit()
            call = spawn()
            call_id = call.object_id
            if not isinstance(call_id, str) or not re.fullmatch(r"fc-[A-Za-z0-9]+", call_id):
                raise ValueError("Training submission did not return a valid child call ID")
            atomic_json(call_path, {**record, "phase": "submitted", "call_id": call_id})
            self.commit()
        remaining = self.payload["deadline_unix"] - self.clock()
        result = call.get(timeout=max(0, remaining))
        reload()
        validate_training_result(result, cell)
        atomic_json(result_path, {**identity, "call_id": call_id, "result": result})
        self.result["training"][cell] = result
        self.save_result()
        return result

    def save_result(self) -> None:
        atomic_json(self.root / "result.json", self.result)
        self.commit()

    def finish(self, returncode: int) -> None:
        self.save_result()
        atomic_json(self.root / "status.json", {
            "terminal": True, "returncode": returncode, "finished_at_unix": self.clock(),
            "result_sha256": file_sha256(self.root / "result.json"),
        })
        self.commit()

    def interrupt(self, error: BaseException) -> None:
        self.save_result()
        progress_path = self.root / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        record = {
            "terminal": False, "phase": "interrupted", "interrupted_at_unix": self.clock(),
            "error_type": type(error).__name__, "message": str(error),
            "interrupted_phase": progress.get("phase"),
            "traceback": "".join(traceback.format_exception(error)),
        }
        atomic_json(self.root / "interruption.json", record)
        atomic_json(self.root / "status.json", record)
        self.commit()
