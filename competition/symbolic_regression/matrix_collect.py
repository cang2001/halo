"""Recover an existing Modal GRPO call and write a local report; never launch training.

Run with the existing Modal SDK environment:
  python matrix_collect.py --run-dir /absolute/path/to/the/launched/run
"""

import argparse
import hashlib
import importlib
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)
ALLOWED_SUFFIXES = {".json", ".jsonl", ".txt", ".yaml", ".log"}
FORBIDDEN_PARTS = {"adapter", "policies", "checkpoints", "dataset", "source"}
RESERVED = {"function_call.json", "collection.json", "collection_error.json", "RESULTS.txt"}
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def json_text(value: dict) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def safe_artifact_path(run_dir: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("Artifact name must be a nonempty POSIX relative path")
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or str(relative) != name
        or ".." in relative.parts
        or set(relative.parts) & FORBIDDEN_PARTS
        or name in RESERVED
        or relative.suffix not in ALLOWED_SUFFIXES
    ):
        raise ValueError(f"Unsafe or excluded artifact path: {name}")
    destination = run_dir.joinpath(*relative.parts)
    if not destination.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError(f"Artifact path escapes the run directory: {name}")
    current = run_dir
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Artifact path contains a symbolic link: {name}")
    if destination.exists() and not destination.is_file():
        raise ValueError(f"Artifact destination is not a file: {name}")
    return destination


def validate_result(run_dir: Path, manifest: dict, result: dict) -> list[tuple[Path, str]]:
    if not isinstance(result, dict) or result.get("run_id") != manifest["run_id"]:
        raise ValueError("Returned result has a different run identity")
    if type(result.get("returncode")) is not int or result["returncode"] not in {0, 1}:
        raise ValueError("Returned result lacks a valid terminal status")
    if result.get("remote_root") != f"/model-cache/matrix-grpo/{manifest['run_id']}":
        raise ValueError("Returned result has an unexpected remote output directory")
    files = result.get("files")
    if not isinstance(files, dict):
        raise ValueError("Returned result lacks text artifacts")
    writes, total = [], 0
    for name, content in files.items():
        destination = safe_artifact_path(run_dir, name)
        if not isinstance(content, str):
            raise ValueError(f"Artifact is not text: {name}")
        size = len(content.encode("utf-8"))
        total += size
        if size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("Returned text artifacts exceed the collector's bounded size limit")
        if (
            name == "launch.json"
            and destination.exists()
            and json.loads(content) != json.loads(destination.read_text())
        ):
            raise ValueError("Returned launch provenance differs from the local launch record")
        writes.append((destination, content))
    return writes


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def percentage(value) -> str:
    return "unavailable" if value is None else f"{100 * value:.3f}%"


def report_text(run_dir: Path, collection: dict) -> str:
    result = read_json(run_dir / "result.json")
    training = {**result.get("training", {}), **read_json(run_dir / "training/training_result.json")}
    config = read_json(run_dir / "training/training_config.json")
    before = read_json(run_dir / "before/summary.json") or result.get("before", {})
    after = read_json(run_dir / "after/summary.json") or result.get("after", {})
    initial_request = read_json(run_dir / "before-request.json")
    succeeded = collection["returncode"] == 0 and result.get("completed") is True and training.get("completed") is True
    if succeeded:
        status = "COMPLETED: the bounded GRPO pilot and before/after evaluation finished."
    elif collection["returncode"] != 0:
        status = "FAILED: the remote pilot returned an error; this is not a successful training result."
    else:
        status = "INCOMPLETE EVIDENCE: the remote call returned, but verified completion records are missing."
    lines = [
        status,
        "",
        f"Run: {collection['run_id']}",
        f"Existing Modal call: {collection['call_id']}",
        f"Remote artifacts: {collection['remote_root']}",
        f"Local artifacts: {run_dir}",
        f"Collected at: {collection['collected_at_utc']}",
        "",
    ]
    if training:
        for label, key in (
            ("Optimizer updates", "optimizer_steps"),
            ("Fresh rollout rounds", "fresh_rollout_rounds"),
            ("Groups with reward variation", "mixed_reward_groups"),
            ("Updates with positive gradient norm", "positive_gradient_steps"),
            ("Adapter weights changed", "adapter_weights_changed"),
            ("Distinct training tasks sampled", "distinct_training_tasks_sampled"),
            ("Unique generated formula structures", "unique_generated_structures"),
            ("Stop reason", "stop_reason"),
        ):
            if key in training:
                lines.append(f"{label}: {training[key]}")
        lines.append("")
    model = config.get("model") or before.get("provenance", {}).get("model")
    revision = config.get("revision") or before.get("provenance", {}).get("revision")
    lines.extend(
        [
            f"Model: {model or 'not recorded'}",
            f"Pinned revision: {revision or 'not recorded'}",
            f"Initial adapter: {config.get('initial_adapter', initial_request.get('adapter_path', 'not recorded'))}",
            f"Final adapter: {training.get('adapter_path', 'not exported')}",
            f"Frozen source snapshot: {run_dir / 'source'}",
            f"Source hashes: {run_dir / 'launch.json'}",
            "",
        ]
    )
    if before or after:
        lines.append("Held-out evaluation: stabilized 1% relative-error coverage")
        for partition in ("all_tasks", "validation", "held_out"):
            left = (
                before.get("all_tasks", {})
                if partition == "all_tasks"
                else before.get("by_task_partition", {}).get(partition, {})
            )
            right = (
                after.get("all_tasks", {})
                if partition == "all_tasks"
                else after.get("by_task_partition", {}).get(partition, {})
            )
            if not left and not right:
                continue
            lines.append(f"  {partition}: {left.get('tasks', right.get('tasks', '?'))} tasks; eight samples per task")
            for label, key in (
                ("Mean of all eight samples", "mean_all8_test_coverage_1pct"),
                ("Validation-selected formula", "mean_selected_test_coverage_1pct"),
                ("Valid candidate fraction", "valid_candidate_fraction"),
            ):
                lines.append(f"    {label}: {percentage(left.get(key))} before -> {percentage(right.get(key))} after")
            for phase, stats in (("before", left), ("after", right)):
                if stats:
                    lines.append(
                        f"    {phase} all-eight NMSE: {stats.get('mean_all8_test_nmse')} "
                        f"(missing candidate metrics: {stats.get('candidates_without_test_metrics', '?')}); "
                        f"valid-candidate NMSE: {stats.get('mean_valid_candidates_test_nmse')}"
                    )
                    counts = [
                        f"{label}: {stats[key]}"
                        for label, key in (
                            ("truncated candidates", "truncated_candidates"),
                            ("unclosed thinking", "thinking_unclosed_candidates"),
                            ("selected-formula test failures", "tasks_selected_test_failure"),
                            ("tasks without a selected formula", "tasks_without_selected_formula"),
                        )
                        if key in stats
                    ]
                    if counts:
                        lines.append(f"    {phase} counts: " + "; ".join(counts))
        for phase, summary in (("before", before), ("after", after)):
            if "test_status_counts" in summary:
                counts = summary["test_status_counts"]
                lines.append(
                    f"  {phase} candidate test outcomes: evaluated={counts.get('evaluated', 0)}, "
                    f"invalid={counts.get('invalid_candidate', 0)}, "
                    f"numerical failures={counts.get('test_numerical_failure', 0)}"
                )
        lines.extend(
            [
                "",
                "Coverage counts invalid or truncated candidates as zero. It is not arithmetic exact-answer accuracy.",
                "Coverage tolerance: 0.01 * max(abs(y), 0.001 * RMS(y_fit), 1e-12).",
                "Constants fit 144 visible rows; each chosen formula is selected using 48 validation rows before 48 test rows are evaluated.",
                "An undefined all-eight NMSE is not zero; valid-candidate NMSE uses a different denominator.",
                "Truncated-candidate and unclosed-thinking counts can overlap.",
                "",
            ]
        )
    lines.extend(
        [
            "Only nine preselected evaluation tasks are measured; no convergence or broader generalization claim.",
            "The stock clipped GRPO objective uses group-normalized rewards and beta=0.",
            "Thinking remains enabled. Separate vLLM rollouts use BF16 adapters; cross-engine importance correction is disabled.",
            "Training-round rewards involve different sampled tasks; a rising reward curve alone does not demonstrate improvement.",
            "No model weights were downloaded. Collecting this call does not rerun training.",
        ]
    )
    if collection["returncode"] != 0:
        lines.extend(["", f"Failure details: {run_dir / 'failure.txt'}"])
    return "\n".join(lines) + "\n"


def collect(run_dir: Path, *, refresh: bool = False, call_factory=None) -> dict:
    run_dir = Path(run_dir).resolve(strict=True)
    manifest = read_json(run_dir / "function_call.json")
    if not isinstance(manifest.get("call_id"), str) or not manifest["call_id"].startswith("fc-"):
        raise ValueError("function_call.json must identify the existing Modal function call")
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"].isalnum():
        raise ValueError("function_call.json must contain the original run ID")
    cached = read_json(run_dir / "collection.json")
    if cached and (cached.get("call_id"), cached.get("run_id")) != (manifest["call_id"], manifest["run_id"]):
        raise ValueError("Collection receipt belongs to a different Modal call")
    if cached and not refresh:
        intact = all(
            safe_artifact_path(run_dir, name).is_file() and sha256_file(safe_artifact_path(run_dir, name)) == digest
            for name, digest in cached["artifacts_sha256"].items()
        )
        if intact:
            atomic_text(run_dir / "RESULTS.txt", report_text(run_dir, cached))
            return cached
    if call_factory is None:
        modal = importlib.import_module("modal")
        call_factory = modal.FunctionCall.from_id
    logger.info("Waiting for existing Modal call %s; no job will be launched", manifest["call_id"])
    try:
        result = call_factory(manifest["call_id"]).get()
        writes = validate_result(run_dir, manifest, result)
        hashes = {}
        for destination, content in writes:
            safe_artifact_path(run_dir, destination.relative_to(run_dir).as_posix())
            atomic_text(destination, content)
            hashes[destination.relative_to(run_dir).as_posix()] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        receipt = {
            "call_id": manifest["call_id"],
            "run_id": manifest["run_id"],
            "remote_root": result["remote_root"],
            "returncode": result["returncode"],
            "collected_at_utc": datetime.now(UTC).isoformat(),
            "artifacts_sha256": hashes,
        }
        atomic_text(run_dir / "collection.json", json_text(receipt))
        atomic_text(run_dir / "RESULTS.txt", report_text(run_dir, receipt))
        return receipt
    except Exception as error:
        failure = {
            "call_id": manifest["call_id"],
            "run_id": manifest["run_id"],
            "error_type": type(error).__name__,
            "message": str(error),
            "training_state": "unknown_from_collection",
        }
        atomic_text(run_dir / "collection_error.json", json_text(failure))
        atomic_text(
            run_dir / "RESULTS.txt",
            "COLLECTION FAILED: training completion could not be established.\n"
            f"Existing call: {manifest['call_id']}\nError type: {type(error).__name__}\n"
            "No training job was relaunched. Retry this collector to recover the same call.\n"
            f"Details: {run_dir / 'collection_error.json'}\n",
        )
        raise


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--refresh", action="store_true", help="Refetch the same existing call, even if local files verify"
    )
    args = parser.parse_args()
    receipt = collect(args.run_dir, refresh=args.refresh)
    logger.info(
        "Collected %d text artifacts; remote returncode=%d; report=%s",
        len(receipt["artifacts_sha256"]),
        receipt["returncode"],
        args.run_dir / "RESULTS.txt",
    )
    if receipt["returncode"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
