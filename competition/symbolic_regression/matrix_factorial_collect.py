"""Collect one existing factorial Modal call, enforce its deadline, and never launch work."""

import argparse
import fcntl
import hashlib
import importlib
import json
import logging
import math
import re
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

try:
    from .matrix_collect import atomic_text, json_text, read_json, safe_artifact_path, sha256_file
except ImportError:  # Direct host entrypoint; this module imports no Halo/model dependencies.
    from matrix_collect import atomic_text, json_text, read_json, safe_artifact_path, sha256_file

logger = logging.getLogger(__name__)
VOLUME = "halo-symbolic-regression-models"
CELLS = ("original", "cookbook_sft", "grpo_only", "sft_grpo")
KNOWN_FILES = (
    "launch.json",
    "config.yaml",
    "budget.json",
    "allocation.json",
    "progress.json",
    "status.json",
    "interruption.json",
    "result.json",
    "failure.txt",
    "events.jsonl",
    *(f"preflight/{cell}/summary.json" for cell in CELLS[:2]),
    *(f"preflight/{cell}/evaluation_receipt.json" for cell in CELLS[:2]),
    *(f"evaluations/{cell}/{name}.json" for cell in CELLS for name in ("summary", "selections")),
    *(f"evaluations/{cell}/evaluation_receipt.json" for cell in CELLS),
    *(f"training/{cell}/{name}.json" for cell in CELLS[2:] for name in ("training_config", "training_result")),
    *(f"training/{cell}/{name}.json" for cell in CELLS[2:] for name in ("call", "call_result")),
    *(f"training/{cell}/{name}.json" for cell in CELLS[2:]
      for name in (
          "status", "initial_weights", "training_failure", "training_interruption",
          "terminal_validation_failure", "arm_failure",
      )),
    *(f"training/{cell}/failure.txt" for cell in CELLS[2:]),
    *(f"training/{cell}/{name}.jsonl" for cell in CELLS[2:] for name in ("step_metrics", "validation_history")),
)
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
CALL_FILE_WAIT_SECONDS = 600
DEFAULT_MODAL = "modal"
DEFAULT_PLOT_PYTHON = sys.executable


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def load_launch(run_dir: Path) -> dict:
    launch = read_json(run_dir / "launch.json")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", launch.get("run_id", "")):
        raise ValueError("Launch must identify one safe run ID")
    if not re.fullmatch(r"ap-[A-Za-z0-9]+", launch.get("app_id", "")):
        raise ValueError("Launch must identify the existing Modal app")
    deadline = launch.get("deadline_unix")
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("Launch must freeze a finite absolute deadline")
    if not isinstance(launch.get("budget_contract"), dict) or not launch["budget_contract"]:
        raise ValueError("Launch must contain its budget contract")
    if not isinstance(launch.get("source_sha256"), dict) or not launch["source_sha256"]:
        raise ValueError("Launch must contain frozen source hashes")
    return launch


def validate_files(run_dir: Path, launch: dict, files: dict) -> tuple[list[tuple[Path, str]], list[str]]:
    if not isinstance(files, dict):
        raise ValueError("Returned artifacts must be a text mapping")
    writes, excluded, total = [], [], 0
    for name, content in files.items():
        # Validate path syntax even for excluded files, rather than quietly accepting traversal.
        path = Path(name) if isinstance(name, str) else None
        if path is None or path.is_absolute() or ".." in path.parts or "\\" in name or "\x00" in name:
            raise ValueError("Returned artifact has an unsafe relative path")
        if name not in KNOWN_FILES:
            excluded.append(name)
            continue
        destination = safe_artifact_path(run_dir, name)
        if not isinstance(content, str):
            raise ValueError("Collected artifacts must contain text")
        size = len(content.encode("utf-8"))
        total += size
        if size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("Collected text exceeds the bounded small-artifact limit")
        if name == "launch.json":
            if json.loads(content) != launch:
                raise ValueError("Remote launch differs from the frozen local launch")
            continue
        writes.append((destination, content))
    return writes, excluded


def save_result(run_dir: Path, launch: dict, result: dict, *, recovery_only: bool = False) -> dict:
    if not isinstance(result, dict) or result.get("run_id") != launch["run_id"]:
        raise ValueError("Returned result belongs to a different run")
    expected = f"/model-cache/matrix-factorial/{launch['run_id']}"
    if result.get("remote_root") != expected:
        raise ValueError("Returned result has a different remote root")
    if type(result.get("returncode")) is not int or result["returncode"] not in (0, 1):
        raise ValueError("Returned result lacks a terminal status")
    writes, excluded = validate_files(run_dir, launch, result.get("files"))
    hashes = {}
    for destination, content in writes:
        atomic_text(destination, content)
        hashes[destination.relative_to(run_dir).as_posix()] = hashlib.sha256(content.encode()).hexdigest()
    receipt = {
        "run_id": launch["run_id"],
        "app_id": launch["app_id"],
        "remote_root": expected,
        "returncode": result["returncode"],
        "remote_terminal_status": "unverified" if recovery_only else "verified",
        "collected_at_utc": timestamp(),
        "artifacts_sha256": hashes,
        "excluded_artifacts": excluded,
    }
    if recovery_only:
        receipt["recovery_only"] = True
    atomic_text(run_dir / "collection.json", json_text(receipt))
    return receipt


def stop_app(app_id: str, modal_cli: str = DEFAULT_MODAL) -> dict:
    """Stop exactly one recorded app under the explicitly authorized profile."""
    command = [modal_cli, "app", "stop", "--profile", "pilancilab", "--yes", app_id]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    return {"returncode": result.returncode, "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]}


class DeadlineGuard:
    """An independent thread can stop the app even while result polling is stuck in network I/O."""

    def __init__(self, run_dir: Path, launch: dict, stop, *, clock=time.time):
        self.run_dir, self.launch, self.stop, self.clock = run_dir, launch, stop, clock
        self.done, self.expired = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self._watch, daemon=True, name="factorial-deadline")

    def _watch(self):
        while not self.done.wait(min(30, max(0, self.launch["deadline_unix"] - self.clock()))):
            if self.clock() >= self.launch["deadline_unix"]:
                self.expired.set()
                self.stop_recorded("global_deadline", budget=True)
                if self.stopped or self.done.wait(30):
                    return

    def stop_recorded(self, reason: str, *, budget: bool = False) -> dict:
        with self.lock:
            if self.stopped:
                return read_json(self.run_dir / "app_stop.json")
            record = {
                "app_id": self.launch["app_id"],
                "run_id": self.launch["run_id"],
                "reason": reason,
                "attempted_at_utc": timestamp(),
                "profile": "pilancilab",
            }
            if budget:
                record["deadline_unix"] = self.launch["deadline_unix"]
                atomic_text(self.run_dir / "budget_stop.json", json_text({**record, "status": "requested"}))
            attempts = []
            for _ in range(3):
                try:
                    outcome = self.stop(self.launch["app_id"])
                except Exception as error:
                    outcome = {"returncode": None, "error_type": type(error).__name__, "error": str(error)}
                attempts.append(outcome)
                if outcome.get("returncode") == 0:
                    self.stopped = True
                    break
            record.update(status="stopped" if self.stopped else "stop_failed", attempts=attempts)
            atomic_text(self.run_dir / "app_stop.json", json_text(record))
            if budget:
                atomic_text(self.run_dir / "budget_stop.json", json_text(record))
            if self.stopped:
                self.done.set()
            return record


def recover_files(launch: dict, *, volume_factory=None) -> tuple[dict, dict]:
    """Fetch only known small committed reports; never enumerate or fetch model weights/rollouts."""
    if volume_factory is None:
        modal = importlib.import_module("modal")
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)
    else:
        volume = volume_factory()
    files, errors, total = {}, {}, 0
    for name in KNOWN_FILES:
        try:
            chunks, size = [], 0
            for chunk in volume.read_file(f"/matrix-factorial/{launch['run_id']}/{name}"):
                size += len(chunk)
                if size > MAX_FILE_BYTES or total + size > MAX_TOTAL_BYTES:
                    raise ValueError("Recovered artifact exceeds the small-file limit")
                chunks.append(chunk)
            files[name] = b"".join(chunks).decode("utf-8")
            total += size
        except Exception as error:
            errors[name] = {"type": type(error).__name__, "message": str(error)[:500]}
    return files, errors


def render_report(run_dir: Path, *, plot_python: str = DEFAULT_PLOT_PYTHON) -> None:
    script = Path(__file__).with_name("matrix_factorial_report.py")
    if not script.is_file():
        raise FileNotFoundError("The factorial report entrypoint is not available yet")
    subprocess.run([plot_python, str(script), "--run-dir", str(run_dir)], check=True, timeout=180)


def collect(
    run_dir: Path,
    *,
    call_factory=None,
    recover=None,
    stop=None,
    report=None,
    clock=time.time,
    sleep=time.sleep,
    call_wait: float = CALL_FILE_WAIT_SECONDS,
) -> dict:
    run_dir = Path(run_dir).resolve(strict=True)
    launch = load_launch(run_dir)
    guard = DeadlineGuard(run_dir, launch, stop or stop_app, clock=clock)
    guard.thread.start()
    receipt, call_id, terminal_error = None, None, None
    try:
        cached = read_json(run_dir / "collection.json")
        if cached:
            if (cached.get("run_id"), cached.get("app_id")) != (launch["run_id"], launch["app_id"]):
                raise ValueError("Collection receipt refers to another run/app")
            if (
                not cached.get("recovery_only", False)
                and cached.get("remote_terminal_status", "verified") == "verified"
                and all(
                    safe_artifact_path(run_dir, name).is_file()
                    and sha256_file(safe_artifact_path(run_dir, name)) == digest
                    for name, digest in cached["artifacts_sha256"].items()
                )
            ):
                receipt = cached
        if receipt is None:
            wait_until = min(clock() + call_wait, launch["deadline_unix"])
            while not (run_dir / "function_call.json").exists():
                if guard.expired.is_set() or clock() >= launch["deadline_unix"]:
                    raise TimeoutError("Global deadline reached before the call record appeared")
                if clock() >= wait_until:
                    raise RuntimeError("Existing function call record did not appear within ten minutes")
                sleep(min(5, wait_until - clock()))
            manifest = read_json(run_dir / "function_call.json")
            call_id = manifest.get("call_id")
            if not isinstance(call_id, str) or not re.fullmatch(r"fc-[A-Za-z0-9]+", call_id):
                raise ValueError("Call record must identify one existing Modal function call")
            if (
                manifest.get("run_id") != launch["run_id"]
                or manifest.get("app_id", launch["app_id"]) != launch["app_id"]
            ):
                raise ValueError("Call record does not match the frozen launch run/app")
            if call_factory is None:
                call_factory = importlib.import_module("modal").FunctionCall.from_id
            call = call_factory(call_id)
            while True:
                remaining = launch["deadline_unix"] - clock()
                if guard.expired.is_set() or remaining <= 0:
                    raise TimeoutError("Global experiment deadline reached")
                try:
                    result = call.get(timeout=min(30, remaining))
                except TimeoutError:
                    continue
                receipt = save_result(run_dir, launch, result)
                receipt["call_id"] = call_id
                atomic_text(run_dir / "collection.json", json_text(receipt))
                break
        guard.stop_recorded("terminal_result_saved")
    except Exception as error:
        terminal_error = {
            "run_id": launch["run_id"],
            "app_id": launch["app_id"],
            "call_id": call_id,
            "error_type": type(error).__name__,
            "message": str(error),
            "at_utc": timestamp(),
        }
        atomic_text(run_dir / "collection_error.json", json_text(terminal_error))
        at_deadline = guard.expired.is_set() or clock() >= launch["deadline_unix"]
        guard.stop_recorded("global_deadline" if at_deadline else "collection_failed", budget=at_deadline)
        try:
            files, errors = (recover or recover_files)(launch)
            receipt = save_result(
                run_dir,
                launch,
                {
                    "run_id": launch["run_id"],
                    "remote_root": f"/model-cache/matrix-factorial/{launch['run_id']}",
                    "returncode": 1,
                    "files": files,
                },
                recovery_only=True,
            )
            receipt["call_id"] = call_id
            atomic_text(run_dir / "collection.json", json_text(receipt))
            atomic_text(run_dir / "recovery.json", json_text({"fetched": sorted(files), "errors": errors}))
        except Exception as recovery_error:
            atomic_text(
                run_dir / "recovery_error.json",
                json_text({"error_type": type(recovery_error).__name__, "message": str(recovery_error)}),
            )
    finally:
        if guard.stopped:
            guard.done.set()
    try:
        (report or render_report)(run_dir)
    except Exception as error:
        atomic_text(
            run_dir / "report_error.json", json_text({"error_type": type(error).__name__, "message": str(error)})
        )
        atomic_text(
            run_dir / "RESULTS.txt",
            "Factorial report unavailable; inspect committed cell summaries.\n"
            "Missing cells are unavailable, never zero. No training was relaunched.\n",
        )
    if not guard.stopped:
        # Keep the independent watchdog alive if the stop API failed before the deadline.
        guard.thread.join()
    return {"collection": receipt, "error": terminal_error, "app_stop": read_json(run_dir / "app_stop.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--modal-cli", default=DEFAULT_MODAL)
    parser.add_argument("--plot-python", default=DEFAULT_PLOT_PYTHON)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".factorial-collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = collect(
            args.run_dir,
            stop=lambda app: stop_app(app, args.modal_cli),
            report=lambda path: render_report(path, plot_python=args.plot_python),
        )
    logger.info(
        "Existing factorial call collected; stopped=%s; report=%s",
        result["app_stop"].get("status"),
        args.run_dir / "RESULTS.txt",
    )
    if result["error"] or (result["collection"] or {}).get("returncode") != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
