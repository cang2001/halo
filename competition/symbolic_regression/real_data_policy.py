"""Immutable adapters from complete GRPO checkpoints for application-data evaluation."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from competition.symbolic_regression.generate_thinking_vllm import atomic_json, file_sha256
from competition.symbolic_regression.matrix_rollout import policy_files, verify_policy


def snapshot_checkpoint(source: Path, destination: Path, model: str, revision: str, step: int) -> dict:
    """Copy a complete, fixed-step adapter and reject changing or incomplete source files."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        verify_policy(destination, model, revision)
        record = json.loads((destination / "policy_provenance.json").read_text())
        if record.get("source_checkpoint") != str(source) or record.get("policy_step") != step:
            raise ValueError("Existing evaluation adapter belongs to another checkpoint")
        return record
    state_path = source / "trainer_state.json"
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    if state.get("global_step") != step:
        raise ValueError("Source checkpoint does not contain the requested optimizer step")
    config = json.loads((source / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != model or config.get("revision") not in (None, revision):
        raise ValueError("Source checkpoint differs from the requested base model")
    weights = sorted(source.glob("adapter_model*.safetensors"))
    if not weights or any(path.stat().st_size <= 0 for path in weights):
        raise ValueError("Source checkpoint lacks complete adapter weights")
    files = [source / "adapter_config.json", *weights]
    before = {path.name: file_sha256(path) for path in files}
    state_digest = hashlib.sha256(state_bytes).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=destination.parent))
    try:
        for path in files:
            shutil.copyfile(path, temporary / path.name)
        if (
            before != policy_files(temporary)
            or before != {path.name: file_sha256(path) for path in files}
            or state_digest != file_sha256(state_path)
        ):
            raise ValueError("Checkpoint changed while copying its evaluation adapter")
        record = {
            "model": model,
            "revision": revision,
            "method": "GRPO adapter copied from a completed optimizer checkpoint",
            "policy_step": step,
            "source_checkpoint": str(source),
            "source_trainer_state_sha256": state_digest,
            "files": before,
            "selection": "Fixed optimizer step chosen before application-data evaluation",
        }
        atomic_json(temporary / "policy_provenance.json", record)
        verify_policy(temporary, model, revision)
        temporary.replace(destination)
        return record
    except BaseException:
        shutil.rmtree(temporary)
        raise
