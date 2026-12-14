"""Verify fresh rollout ordering, policy identity, and real stock-GRPO CPU updates."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer

from competition.symbolic_regression import matrix_grpo_runtime as training
from competition.symbolic_regression import matrix_rollout as rollouts
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS, atomic_json, file_sha256


def configuration(tmp_path, model=rollouts.MODEL):
    return {
        "model": model,
        "revision": MODEL_REVISIONS[model],
        "initial_adapter": str(tmp_path / "initial"),
        "dataset_root": str(tmp_path / "dataset"),
        "train_file": str(tmp_path / "dataset/train.jsonl"),
        "output_dir": str(tmp_path / "run"),
        "seed": 123,
        "max_steps": 16,
        "max_prompt_tokens": 24576,
        "max_completion_tokens": 4096,
        "learning_rate": 5e-6,
    }


def test_yaml_is_bounded_and_actual_grpo_config_fields_are_supported(tmp_path):
    path = Path(training.__file__).with_name("matrix-grpo-qwen3-32b.yaml")
    config = training.read_config(path)
    values = training.trainer_config_values(config)
    values.update(output_dir=str(tmp_path), use_cpu=True, bf16=False)
    args = GRPOConfig(**values)
    assert args.loss_type == "grpo" and args.beta == 0 and args.epsilon == 0.2
    assert args.generation_batch_size == 32 and args.num_generations == 8
    assert args.steps_per_generation == 32 and args.gradient_accumulation_steps == 8
    assert args.gradient_accumulation_steps % (args.steps_per_generation * args.num_iterations) != 0
    assert args.chat_template_kwargs == {"enable_thinking": True}
    assert args.use_vllm is False and args.vllm_importance_sampling_correction is False


@pytest.mark.parametrize("model", MODEL_REVISIONS)
def test_config_accepts_both_pinned_sizes_and_rejects_wrong_revisions(tmp_path, model):
    config = configuration(tmp_path, model)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    assert training.read_config(path) == config
    path.write_text(yaml.safe_dump({**config, "revision": "wrong-revision"}))
    with pytest.raises(ValueError, match="pinned"):
        training.read_config(path)


def test_export_rejects_wrong_revision_before_writing_an_adapter(tmp_path):
    config = {**configuration(tmp_path, "Qwen/Qwen3-14B"), "revision": rollouts.REVISION}
    output = tmp_path / "adapter"
    with pytest.raises(ValueError, match="pinned"):
        training.export_policy(object(), output, config, 0, {})
    assert not output.exists()


def test_response_cannot_substitute_another_supported_model():
    request = {"model": "Qwen/Qwen3-14B", "revision": MODEL_REVISIONS["Qwen/Qwen3-14B"]}
    response = {"model": rollouts.MODEL, "revision": rollouts.REVISION}
    with pytest.raises(ValueError, match="different policy identity: model"):
        training.validate_response(request, response, None, set(), 0)


def test_prompt_grouping_preserves_whole_matrices_and_refuses_mixed_or_heldout_groups():
    rows = [
        {"task_id": str(i), "task_partition": "train", "prompt": [{"role": "user", "content": str(i)}]}
        for i in range(4)
    ]
    lookup = {training.prompt_key(row["prompt"]): row for row in rows}
    prompts = [row["prompt"] for row in rows for _ in range(8)]
    assert [task["id"] for task in training.group_prompts(prompts, lookup)] == list("0123")
    broken = list(prompts)
    broken[1] = rows[1]["prompt"]
    with pytest.raises(ValueError, match="contiguous"):
        training.group_prompts(broken, lookup)
    rows[0]["task_partition"] = "validation"
    with pytest.raises(ValueError, match="Held-out"):
        training.group_prompts(prompts, lookup)


@pytest.mark.parametrize("model", MODEL_REVISIONS)
def test_policy_provenance_and_requested_version_are_enforced(tmp_path, model):
    revision = MODEL_REVISIONS[model]
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    atomic_json(
        adapter / "adapter_config.json",
        {
            "base_model_name_or_path": model,
            "revision": revision,
            "peft_type": "LORA",
            "r": 128,
            "bias": "none",
        },
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    atomic_json(
        adapter / "policy_provenance.json",
        {
            "model": model,
            "revision": revision,
            "files": {
                name: file_sha256(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")
            },
        },
    )
    expected = rollouts.verify_policy(adapter, model, revision)
    assert rollouts.verify_policy(adapter, model, revision, expected) == expected
    with pytest.raises(ValueError, match="requested version"):
        rollouts.verify_policy(adapter, model, revision, {**expected, "unexpected": "hash"})
    (adapter / "adapter_model.safetensors").write_bytes(b"updated weights")
    with pytest.raises(ValueError, match="provenance"):
        rollouts.verify_policy(adapter, model, revision)


def test_cpu_stock_grpo_updates_weights_and_requests_fresh_samples_after_updates(tmp_path):
    """Run the exact stock rollout_func/loss path, with tiny CPU weights and deterministic fake tokens."""
    torch.set_num_threads(1)
    torch.manual_seed(123)
    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[EOS]": 2,
        "q": 3,
        **{str(i): i + 4 for i in range(8)},
        "good": 12,
        "bad": 13,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_positions=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
            eos_token_id=2,
            pad_token_id=0,
            bos_token_id=2,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
    )
    before = model.transformer.wte.weight.detach().clone()
    config = configuration(tmp_path)
    values = training.trainer_config_values(config)
    values.update(
        use_cpu=True,
        bf16=False,
        gradient_checkpointing=False,
        max_completion_length=8,
        save_strategy="no",
        disable_tqdm=True,
    )
    args = GRPOConfig(**values)
    rounds, snapshots, reward_counts = [], [], []

    def rollout(prompts, trainer):
        assert len(prompts) == 32
        assert all(len(set(prompts[i : i + 8])) == 1 for i in range(0, 32, 8))
        rounds.append(trainer.state.global_step)
        snapshots.append(model.transformer.wte.weight.detach().clone())
        return {
            "prompt_ids": [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts],
            "completion_ids": [[12 if i % 2 else 13, 2] for i in range(len(prompts))],
            "logprobs": [[-1.0, -1.0] for _ in prompts],
        }

    def reward(completions, completion_ids, **kwargs):
        reward_counts.append(len(completion_ids))
        return [float(tokens[0] == 12) for tokens in completion_ids]

    trainer = GRPOTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([{"prompt": f"q {i}"} for i in range(8)]),
        rollout_func=rollout,
        reward_funcs=reward,
    )
    trainer.train()
    assert trainer.state.global_step == 16
    assert rounds == [0, 4, 8, 12]
    assert reward_counts == [32] * 4
    assert all(not torch.equal(left, right) for left, right in zip(snapshots, snapshots[1:], strict=False))
    assert not torch.equal(before, model.transformer.wte.weight)
    assert any(float(row.get("grad_norm", 0)) > 0 for row in trainer.state.log_history)
    assert all(row.get("frac_reward_zero_std", 0) == 0 for row in trainer.state.log_history)


def test_tensor_fingerprint_compares_weights_not_serialization_metadata(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    save_file({"lora": torch.tensor([1.0, 2.0])}, first / "adapter_model.safetensors", metadata={"note": "one"})
    save_file({"lora": torch.tensor([1.0, 2.0])}, second / "adapter_model.safetensors", metadata={"note": "two"})
    assert training.tensor_fingerprint(first) == training.tensor_fingerprint(second)
    save_file({"lora": torch.tensor([1.0, 3.0])}, second / "adapter_model.safetensors")
    assert training.tensor_fingerprint(first) != training.tensor_fingerprint(second)


def test_nonfinite_gradient_fails_before_success(tmp_path):
    audit = training.TrainingAudit(tmp_path)
    with pytest.raises(ValueError, match="Non-finite"):
        audit.on_log(None, type("State", (), {"global_step": 1})(), None, logs={"grad_norm": float("nan")})
    audit.on_log(None, type("State", (), {"global_step": 1})(), None, logs={"grad_norm": 1.0})
    assert audit.positive_gradients == 1
    assert json.loads((tmp_path / "step_metrics.jsonl").read_text())["step"] == 1


def test_zero_signal_guard_is_fixed_and_persists_failure(tmp_path):
    training.require_learning_signal([{"mixed_groups": 0}], tmp_path)
    training.require_learning_signal([{"mixed_groups": 0}, {"mixed_groups": 1}], tmp_path)
    with pytest.raises(RuntimeError, match="two consecutive"):
        training.require_learning_signal([{"mixed_groups": 0}, {"mixed_groups": 0}], tmp_path)
    result = json.loads((tmp_path / "training_result.json").read_text())
    assert result["completed"] is False
    assert result["stop_reason"] == "two_consecutive_rounds_without_reward_variation"
