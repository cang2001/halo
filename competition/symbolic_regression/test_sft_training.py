"""Check the archived SFT masking, checkpoint, and convergence contracts without loading a model."""

import json

import pytest

from competition.symbolic_regression import numeracy_data, sft_convergence, sft_train


class CharacterTokenizer:
    eos_token_id = 0

    def __init__(self, prefix="chat prefix"):
        self.prefix = prefix

    def apply_chat_template(self, prompt, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        return self.prefix

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(character) for character in text]

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(chr(token) for token in tokens)


def test_supervision_masks_the_whole_prompt_and_keeps_answer_plus_eos():
    tokenizer = CharacterTokenizer()
    encoded = sft_train.encode_supervised_row({"prompt": [], "answer": "12.50"}, tokenizer)
    answer = [ord(character) for character in "12.50"] + [tokenizer.eos_token_id]
    assert encoded["input_ids"] == [ord(character) for character in tokenizer.prefix] + answer
    assert encoded["labels"] == [-100] * len(tokenizer.prefix) + answer


@pytest.mark.parametrize("prefix,answer", [("x" * 513, "1"), ("prefix", "1" * 128)])
def test_overlong_prompt_or_answer_is_rejected_without_truncation(prefix, answer):
    with pytest.raises(ValueError, match="no truncation"):
        sft_train.encode_supervised_row({"prompt": [], "answer": answer}, CharacterTokenizer(prefix))


@pytest.mark.parametrize("violation", ["validation", "duplicate"])
def test_training_loader_rejects_heldout_or_duplicate_rows(tmp_path, violation):
    row = {
        "id": "example",
        "split": "train",
        "answer": "2",
        "prompt": [
            {"role": "system", "content": numeracy_data.SYSTEM},
            {"role": "user", "content": "1+1="},
        ],
    }
    rows = [row, row] if violation == "duplicate" else [{**row, "split": "validation"}]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    with pytest.raises(ValueError, match="heldout row or duplicate"):
        sft_train.load_training_rows(path)


def test_two_stable_training_windows_are_required_for_convergence():
    history = [
        {"step": epoch * 64, "epoch": epoch, "train_probe_loss": 0.2, "validation_loss": 0.3}
        for epoch in range(1, 6)
    ]
    assert sft_convergence.convergence_status(history[:-1])["train_converged"] is False
    assert sft_convergence.convergence_status(history)["train_converged"] is True
    history[-1]["train_probe_loss"] = 0.19
    assert sft_convergence.convergence_status(history)["train_converged"] is False


def test_overfitting_does_not_establish_training_convergence():
    history = [
        {"step": epoch * 64, "epoch": epoch, "train_probe_loss": train, "validation_loss": valid}
        for epoch, (train, valid) in enumerate(
            [(0.94, 0.81), (0.38, 0.41), (0.33, 0.37), (0.30, 0.36), (0.29, 0.35), (0.27, 0.38), (0.25, 0.40), (0.23, 0.43)]
        )
    ]
    state = sft_convergence.convergence_status(history)
    assert state["overfit_warning"] is True
    assert state["train_converged"] is False


def test_resume_selects_only_complete_optimizer_checkpoints(tmp_path):
    complete = tmp_path / "checkpoints" / "checkpoint-64"
    partial = tmp_path / "checkpoints" / "checkpoint-128"
    complete.mkdir(parents=True)
    partial.mkdir()
    for name in (
        "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json", "adapter_model.safetensors"
    ):
        (complete / name).write_bytes(b"saved")
    (partial / "adapter_model.safetensors").write_bytes(b"incomplete")
    assert sft_convergence.resolve_resume(tmp_path, "auto") == complete
    with pytest.raises(ValueError, match="optimizer, scheduler, RNG"):
        sft_convergence.resolve_resume(tmp_path, str(partial))


def test_export_keeps_selected_weights_and_hashes_without_optimizer_state(tmp_path):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "adapter_config.json").write_text('{"r":128}')
    (source / "adapter_model.safetensors").write_bytes(b"selected weights")
    (source / "tokenizer.json").write_text("{}")
    (source / "optimizer.pt").write_bytes(b"optimizer state")
    destination = tmp_path / "adapter"
    metadata = {"global_step": 256, "model": "Qwen/Qwen3-14B"}
    sft_convergence.export_adapter(source, destination, metadata)
    provenance = json.loads((destination / "numeracy_provenance.json").read_text())
    assert (destination / "adapter_model.safetensors").read_bytes() == b"selected weights"
    assert not (destination / "optimizer.pt").exists()
    assert provenance["global_step"] == 256
    assert provenance["files"] == {
        name: sft_train.sha256_file(destination / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    sft_convergence.export_adapter(source, destination, metadata)
    assert not (tmp_path / "adapter_step_256").exists()
