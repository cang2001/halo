"""Validate immutable fixed-step evaluation snapshots without loading a model."""

import json

import pytest

from competition.symbolic_regression import real_data_policy as policy
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS, atomic_json, file_sha256
from competition.symbolic_regression.matrix_rollout import verify_policy


@pytest.fixture
def checkpoint(tmp_path):
    model = "Qwen/Qwen3-14B"
    revision = MODEL_REVISIONS[model]
    source = tmp_path / "checkpoints" / "checkpoint-32"
    source.mkdir(parents=True)
    atomic_json(source / "trainer_state.json", {"global_step": 32})
    atomic_json(source / "adapter_config.json", {
        "base_model_name_or_path": model, "revision": None, "peft_type": "LORA", "r": 128, "bias": "none",
    })
    (source / "adapter_model.safetensors").write_bytes(b"fixed checkpoint adapter bytes")
    return source, tmp_path / "evaluation" / "grpo-step-32", model, revision


def snapshot(checkpoint, step=32):
    source, destination, model, revision = checkpoint
    return policy.snapshot_checkpoint(source, destination, model, revision, step)


def test_snapshot_copies_only_adapter_files_and_records_verifiable_source_step(checkpoint):
    source, destination, model, revision = checkpoint
    (source / "optimizer.pt").write_bytes(b"optimizer state must not be copied")
    record = snapshot(checkpoint)
    assert record["policy_step"] == 32
    assert record["source_checkpoint"] == str(source)
    assert record["source_trainer_state_sha256"] == file_sha256(source / "trainer_state.json")
    assert set(record["files"]) == {"adapter_config.json", "adapter_model.safetensors"}
    assert (destination / "adapter_model.safetensors").read_bytes() == (source / "adapter_model.safetensors").read_bytes()
    hashes = verify_policy(destination, model, revision)
    assert "policy_provenance.json" in hashes
    assert not (destination / "optimizer.pt").exists()
    assert not destination.with_name(destination.name + ".staging").exists()


def test_existing_snapshot_is_immutable_even_after_original_checkpoint_rotates(checkpoint):
    source, destination, model, revision = checkpoint
    first = snapshot(checkpoint)
    hashes = verify_policy(destination, model, revision)
    (source / "adapter_model.safetensors").write_bytes(b"changed source")
    assert snapshot(checkpoint) == first
    assert verify_policy(destination, model, revision) == hashes
    with pytest.raises(ValueError, match="another checkpoint"):
        snapshot(checkpoint, step=48)
    with pytest.raises(ValueError, match="another checkpoint"):
        policy.snapshot_checkpoint(source.parent / "checkpoint-48", destination, model, revision, 32)


def test_wrong_step_is_rejected_before_creating_an_adapter(checkpoint):
    source, destination, *_ = checkpoint
    atomic_json(source / "trainer_state.json", {"global_step": 16})
    with pytest.raises(ValueError, match="requested optimizer step"):
        snapshot(checkpoint)
    assert not destination.exists()


def test_wrong_model_is_rejected_before_creating_an_adapter(checkpoint):
    source, destination, _, _ = checkpoint
    other = "Qwen/Qwen3-32B"
    with pytest.raises(ValueError, match="requested base model"):
        policy.snapshot_checkpoint(source, destination, other, MODEL_REVISIONS[other], 32)
    assert not destination.exists()


@pytest.mark.parametrize("missing", ["state", "weights", "nonempty_weights"])
def test_incomplete_checkpoint_cannot_publish_a_snapshot(checkpoint, missing):
    source, destination, *_ = checkpoint
    if missing == "state":
        (source / "trainer_state.json").unlink()
    elif missing == "weights":
        (source / "adapter_model.safetensors").unlink()
    else:
        (source / "adapter_model.safetensors").write_bytes(b"")
    with pytest.raises((FileNotFoundError, ValueError)):
        snapshot(checkpoint)
    assert not destination.exists()


@pytest.mark.parametrize("changed", ["weights", "state"])
def test_source_changes_during_copy_are_rejected_and_staging_is_removed(checkpoint, monkeypatch, changed):
    source, destination, *_ = checkpoint
    copy = policy.shutil.copyfile

    def changing_copy(src, dst):
        result = copy(src, dst)
        if src.name == "adapter_model.safetensors":
            if changed == "weights":
                src.write_bytes(b"changed during copy")
            else:
                atomic_json(source / "trainer_state.json", {"global_step": 48})
        return result

    monkeypatch.setattr(policy.shutil, "copyfile", changing_copy)
    with pytest.raises(ValueError, match="changed while copying"):
        snapshot(checkpoint)
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".staging").exists()


def test_step_check_and_source_digest_use_the_same_state_bytes(checkpoint, monkeypatch):
    source, destination, *_ = checkpoint
    digest = policy.file_sha256
    changed = []

    def change_after_step_check(path):
        if path.name == "adapter_config.json" and not changed:
            changed.append(True)
            atomic_json(source / "trainer_state.json", {"global_step": 48})
        return digest(path)

    monkeypatch.setattr(policy, "file_sha256", change_after_step_check)
    with pytest.raises(ValueError, match="changed while copying"):
        snapshot(checkpoint)
    assert not destination.exists()


def test_failed_adapter_verification_cannot_publish_invalid_policy(checkpoint):
    source, destination, *_ = checkpoint
    config = json.loads((source / "adapter_config.json").read_text())
    atomic_json(source / "adapter_config.json", {**config, "r": 64})
    with pytest.raises(ValueError, match="rank-128"):
        snapshot(checkpoint)
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".staging").exists()


def test_copy_cancellation_cleans_partial_snapshot_and_preserves_the_exception(checkpoint, monkeypatch):
    _, destination, *_ = checkpoint

    def interrupt(src, dst):
        dst.write_bytes(b"partial")
        raise KeyboardInterrupt("copy cancelled")

    monkeypatch.setattr(policy.shutil, "copyfile", interrupt)
    with pytest.raises(KeyboardInterrupt, match="copy cancelled"):
        snapshot(checkpoint)
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".staging").exists()
