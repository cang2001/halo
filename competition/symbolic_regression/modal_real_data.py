"""Generate matched application-data evaluations within the shared training budget."""

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
SOURCE = Path(__file__).parent if modal.is_local() else Path("/root/competition/symbolic_regression")
REPOSITORY = SOURCE.parents[1]
sys.path.insert(0, str(REPOSITORY))

from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS, atomic_json  # noqa: E402
from competition.symbolic_regression.matrix_rollout import verify_policy  # noqa: E402
from competition.symbolic_regression.real_data_budget import build_combined_budget  # noqa: E402
from competition.symbolic_regression.real_data_policy import snapshot_checkpoint  # noqa: E402
from competition.symbolic_regression.real_data_supervise import stop_app  # noqa: E402

if not modal.is_local():
    from competition.symbolic_regression.matrix_factorial_rollout import FactorialRolloutEngine

SOURCE_NAMES = (
    "__init__.py", "generate_thinking_vllm.py", "matrix_rollout.py", "matrix_factorial_rollout.py",
    "real_data_policy.py", "real_data_budget.py", "matrix_factorial_collect.py", "matrix_collect.py",
    "real_data_supervise.py",
)
app = modal.App("halo-real-data-14b-evaluation", include_source=False)
volume = modal.Volume.from_name("halo-symbolic-regression-models", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    .env({"HF_HOME": "/model-cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__), "/root/modal_real_data.py")
)
for source_name in SOURCE_NAMES:
    image = image.add_local_file(SOURCE / source_name, f"/root/competition/symbolic_regression/{source_name}")


@app.function(
    image=image, gpu="H200", cpu=(16.0, 16.0), memory=(131072, 131072),
    timeout=3600, startup_timeout=1200, retries=0, max_containers=1, single_use_containers=True,
    volumes={"/model-cache": volume},
)
def generate(payload: dict) -> dict:
    logging.basicConfig(level=logging.INFO)
    volume.reload()
    root = Path("/model-cache/real-data-evaluation") / payload["evaluation_id"]
    root.mkdir(parents=True, exist_ok=True)
    launch_path = root / "launch.json"
    if launch_path.exists() and json.loads(launch_path.read_text()) != payload:
        raise ValueError("Evaluation directory belongs to a different frozen launch")
    atomic_json(launch_path, payload)
    engine = None
    completed = []
    for cell in payload["cells"]:
        volume.reload()
        if time.time() >= payload["deadline_unix"] - 60:
            raise TimeoutError("Shared evaluation budget deadline reached")
        step, adapter = 0, None
        if cell == "cookbook_sft":
            adapter = payload["sft_adapter"]
        elif cell == "sft_grpo":
            step = payload["grpo_step"]
            if payload.get("grpo_adapter"):
                adapter = payload["grpo_adapter"]
                verify_policy(Path(adapter), payload["model"], payload["revision"])
                provenance = json.loads((Path(adapter) / "policy_provenance.json").read_text())
                if provenance.get("policy_step") != step:
                    raise ValueError("Selected GRPO adapter has a different optimizer step")
            else:
                source = Path(payload["training_root"]) / "checkpoints" / f"checkpoint-{step}"
                while not (source / "trainer_state.json").exists():
                    if time.time() >= payload["deadline_unix"] - 600:
                        raise TimeoutError("Requested complete GRPO checkpoint did not arrive within the evaluation budget")
                    logger.info("REAL_DATA_WAIT checkpoint=%s", source)
                    time.sleep(15)
                    volume.reload()
                destination = root / f"grpo-step-{step}"
                snapshot_checkpoint(source, destination, payload["model"], payload["revision"], step)
                volume.commit()
                adapter = str(destination)
        request = {
            "model": payload["model"], "revision": payload["revision"], "round": f"real-{cell}",
            "policy_step": step, "adapter_path": adapter,
            "adapter_files_sha256": verify_policy(Path(adapter), payload["model"], payload["revision"]) if adapter else {},
            "tasks": payload["tasks"], "samples": 8, "seed": payload["seed"], "thinking": True,
            "max_new_tokens": 8192, "max_prompt_tokens": 24576,
        }
        digest = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        response_path = root / f"{cell}.json"
        if response_path.exists():
            response = json.loads(response_path.read_text())
            if response.get("request_sha256") != digest:
                raise ValueError("Completed evaluation cell differs from its frozen request")
        else:
            if engine is None:
                engine = FactorialRolloutEngine(
                    model=payload["model"], revision=payload["revision"], seed=payload["seed"]
                )
            logger.info("REAL_DATA_BEGIN cell=%s step=%d tasks=%d", cell, step, len(request["tasks"]))
            response = engine.generate(request)
            response["request_sha256"] = digest
            atomic_json(response_path, response)
            volume.commit()
        completed.append(cell)
        atomic_json(root / "progress.json", {"completed_cells": completed, "updated_at_unix": time.time()})
        volume.commit()
        logger.info("REAL_DATA_DONE cell=%s seconds=%.1f completions=%d", cell, response["seconds"], len(response["rows"]))
    return {"evaluation_id": payload["evaluation_id"], "remote_root": str(root), "completed_cells": completed}


@app.local_entrypoint()
def main(
    dataset: str,
    output: str,
    training_launch: str,
    sft_adapter: str,
    grpo_step: int = 32,
    grpo_adapter: str = "",
    cells: str = "original,cookbook_sft,sft_grpo",
    prior_evaluation_compute_dollars: float = 0,
):
    logging.basicConfig(level=logging.INFO)
    destination, data_root = Path(output).resolve(), Path(dataset).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((data_root / "manifest.json").read_text())
    model, revision = manifest["model"], manifest["revision"]
    if MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Application evaluation requires the pinned base model")
    workspace = modal.Workspace.from_context()
    workspace.billing.rates()
    old_launch = json.loads(Path(training_launch).read_text())
    if old_launch.get("workspace_name") != workspace.name or (old_launch.get("model"), old_launch.get("revision")) != (model, revision):
        raise ValueError("Training launch and application evaluation identify different models or workspaces")
    if manifest["protocol"]["token_audit"].get("required_before_generation", True):
        raise ValueError("Audit all application prompt lengths before submitting GPU work")
    selected = cells.split(",")
    if not selected or len(set(selected)) != len(selected) or set(selected) - {"original", "cookbook_sft", "sft_grpo"}:
        raise ValueError("Unknown or duplicate application evaluation cells")
    destination.mkdir(parents=True)
    evaluation_id = uuid.uuid4().hex
    started = time.time()
    old_stop_path = Path(training_launch).with_name("app_stop.json")
    old_stopped = None
    if old_stop_path.exists():
        stop_record = json.loads(old_stop_path.read_text())
        if stop_record.get("app_id") == old_launch["app_id"] and stop_record.get("status") == "stopped":
            old_stopped = old_stop_path.stat().st_mtime
    ledger = build_combined_budget(
        old_launch, evaluation_app_id=app.app_id, evaluation_run_id=evaluation_id,
        evaluation_started_at_unix=started, prior_evaluation_compute_dollars=prior_evaluation_compute_dollars,
        evaluation_compute_dollars=8 - prior_evaluation_compute_dollars,
        original_stopped_at_unix=old_stopped,
    )
    atomic_json(destination / "budget-ledger.json", ledger)
    guards = destination / "budget-guards"
    modal_cli = str(Path(sys.executable).with_name("modal"))
    with (destination / "supervisor.log").open("a") as log:
        supervisor = subprocess.Popen(
            [sys.executable, "-m", "competition.symbolic_regression.real_data_supervise",
             "--ledger", str(destination / "budget-ledger.json"), "--output", str(guards),
             "--modal-cli", modal_cli],
            cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "MODAL_PROFILE": os.environ.get("MODAL_PROFILE", "pilancilab")},
        )
    atomic_json(destination / "supervisor_process.json", {"pid": supervisor.pid})
    while not (guards / "ready.json").exists():
        if supervisor.poll() is not None or time.time() > started + 30:
            raise RuntimeError("Shared budget supervisor did not start; GPU evaluation was not submitted")
        time.sleep(0.2)
    rows_path = data_root / manifest["rows"]["file"]
    if hashlib.sha256(rows_path.read_bytes()).hexdigest() != manifest["rows"]["sha256"]:
        raise ValueError("Frozen application prompts changed before launch")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    payload = {
        "evaluation_id": evaluation_id, "app_id": app.app_id, "model": model, "revision": revision,
        "seed": manifest["protocol"]["seed"], "cells": selected, "grpo_step": grpo_step,
        "grpo_adapter": grpo_adapter,
        "sft_adapter": sft_adapter,
        "training_root": f"/model-cache/matrix-factorial/{old_launch['run_id']}/training/sft_grpo",
        "tasks": [{"id": row["task_id"], "prompt": row["prompt"]} for row in rows],
        "dataset_manifest_sha256": hashlib.sha256((data_root / "manifest.json").read_bytes()).hexdigest(),
        "created_at_unix": started,
        "deadline_unix": ledger["jobs"]["evaluation"]["deadline_unix"],
    }
    atomic_json(destination / "launch.json", payload)
    call = generate.spawn(payload)
    atomic_json(destination / "function_call.json", {"call_id": call.object_id, "app_id": app.app_id})
    try:
        result = call.get()
        atomic_json(destination / "generation-complete.json", {**result, "completed_at_unix": time.time()})
    finally:
        stopped = stop_app(modal_cli, app.app_id)
        atomic_json(destination / "app_stop.json", {
            "app_id": app.app_id, "observed_at_unix": time.time(), **stopped,
        })
        recovered, errors = [], {}
        for cell in selected:
            remote = f"/real-data-evaluation/{evaluation_id}/{cell}.json"
            try:
                temporary = destination / f"{cell}.json.tmp"
                with temporary.open("wb") as stream:
                    for chunk in volume.read_file(remote):
                        stream.write(chunk)
                json.loads(temporary.read_text())
                temporary.replace(destination / f"{cell}.json")
                recovered.append(cell)
            except (FileNotFoundError, json.JSONDecodeError) as error:
                errors[cell] = {"type": type(error).__name__, "message": str(error)}
        atomic_json(destination / "collection.json", {"cells": recovered, "errors": errors})
        logger.info("Application evaluation generations downloaded: %s", recovered)
