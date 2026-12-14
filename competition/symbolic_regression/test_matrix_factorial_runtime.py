"""Factorial policy identity, bounded stopping, and the installed native GRPO path."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig

from competition.symbolic_regression import matrix_factorial_rollout as rollouts
from competition.symbolic_regression import matrix_factorial_runtime as training
from competition.symbolic_regression import test_matrix_grpo_runtime as pilot_tests
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS


def configuration(tmp_path, cell="grpo_only", model=rollouts.MODEL):
    return {
        "model": model,
        "revision": MODEL_REVISIONS[model],
        "initial_adapter": None if cell == "grpo_only" else str(tmp_path / "sft"),
        "cell": cell,
        "dataset_root": str(tmp_path / "dataset"),
        "protocol_root": str(tmp_path / "protocol"),
        "train_file": str(tmp_path / "protocol/train.jsonl"),
        "output_dir": str(tmp_path / cell),
        "seed": 20261214,
        "max_steps": 256,
        "max_prompt_tokens": 24576,
        "max_completion_tokens": 8192,
        "learning_rate": 5e-6,
        "validation_interval": 32,
        "early_stopping_patience": 4,
        "min_steps": 64,
        "max_runtime_seconds": 7200,
        "export_reserve_seconds": 180,
        "resume_from_checkpoint": None,
    }


@pytest.mark.parametrize("model", MODEL_REVISIONS)
def test_config_matches_both_arms_and_rejects_unverified_resume_or_wrong_train_file(tmp_path, model):
    first, second = configuration(tmp_path, model=model), configuration(tmp_path, "sft_grpo", model)
    a, b = training.trainer_config_values(first), training.trainer_config_values(second)
    a.pop("output_dir")
    b.pop("output_dir")
    assert a == b
    values = training.trainer_config_values(first)
    values.update(use_cpu=True, bf16=False)
    args = GRPOConfig(**values)
    assert args.max_completion_length == 8192 and args.save_steps == 16 and args.save_total_limit == 2
    assert args.num_generations == 8 and args.generation_batch_size == 32
    assert args.loss_type == "grpo" and args.beta == 0 and not args.save_only_model
    assert args.chat_template_kwargs == {"enable_thinking": True}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(first))
    assert training.read_config(path) == first
    path.write_text(yaml.safe_dump({**first, "resume_from_checkpoint": "checkpoint-16"}))
    with pytest.raises(ValueError, match="resume is untested"):
        training.read_config(path)
    path.write_text(yaml.safe_dump({**first, "train_file": str(tmp_path / "dataset/train.jsonl")}))
    with pytest.raises(ValueError, match="frozen factorial"):
        training.read_config(path)
    path.write_text(yaml.safe_dump({**first, "revision": "wrong-revision"}))
    with pytest.raises(ValueError, match="pinned"):
        training.read_config(path)


def test_zero_adapter_preserves_base_logits_and_detects_nonzero_b():
    torch.manual_seed(4)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=16, n_embd=8, n_layer=1, n_head=2))
    base.eval()
    inputs = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = base(inputs).logits.clone()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=2, target_modules=["c_attn"]))
    model.eval()
    assert training.verify_zero_adapter(model)["zero_b_verified"]
    with torch.no_grad():
        assert torch.equal(expected, model(inputs).logits)
        next(value for name, value in model.named_parameters() if ".lora_B." in name).fill_(1)
    with pytest.raises(ValueError, match="original base"):
        training.verify_zero_adapter(model)


@pytest.mark.parametrize("model", MODEL_REVISIONS)
def test_original_rollout_uses_no_adapter_and_exact_8192_sampling(monkeypatch, model):
    request = {
        "model": model,
        "revision": MODEL_REVISIONS[model],
        "round": "preflight",
        "policy_step": 0,
        "adapter_path": None,
        "adapter_files_sha256": {},
        "samples": 8,
        "seed": 123,
        "max_new_tokens": 8192,
        "max_prompt_tokens": 24576,
        "thinking": True,
        "tasks": [{"id": "matrix-a", "prompt": [{"role": "user", "content": "1 2\n3 4"}]}],
    }
    added = []

    def item(index):
        return SimpleNamespace(index=index, logprobs=[{2: SimpleNamespace(logprob=-0.2)}])

    reply = SimpleNamespace(
        finished=True, request_id="matrix-1-0", prompt_token_ids=[3], outputs=[item(i) for i in range(8)]
    )

    class Engine:
        def add_request(self, *args, **kwargs):
            added.append((args, kwargs))

        def has_unfinished_requests(self):
            return not getattr(self, "done", False)

        def step(self):
            self.done = True
            return [reply]

    engine = rollouts.FactorialRolloutEngine.__new__(rollouts.FactorialRolloutEngine)
    engine.model, engine.revision = model, MODEL_REVISIONS[model]
    engine.engine, engine.tokenizer, engine.eos_ids, engine.call_index = Engine(), object(), {2}, 0
    engine.arguments = {"max_num_seqs": 16}
    engine.vllm = SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)
    engine.sampling_module = SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="final"))
    monkeypatch.setattr(rollouts, "render_prompts", lambda *args: ([{"prompt": "rendered"}], [[3]], 4))
    monkeypatch.setattr(
        rollouts, "completion_row", lambda tokenizer, item, *args: {"token_ids": [2], "sample": item.index}
    )
    result = engine.generate(request)
    assert (result["model"], result["revision"]) == (model, MODEL_REVISIONS[model])
    assert result["adapter_path"] is None and result["engine"]["lora_id"] is None
    assert added[0][1]["lora_request"] is None
    assert added[0][0][2]["max_tokens"] == 8192 and added[0][0][2]["n"] == 8
    assert len(result["rows"]) == 8 and result["completion_ids"] == [[2]] * 8
    with pytest.raises(ValueError, match="original base"):
        rollouts.validate_rollout_request({**request, "adapter_files_sha256": {"bad": "hash"}})
    with pytest.raises(ValueError, match="token limits"):
        rollouts.validate_rollout_request({**request, "max_new_tokens": 4096})


def test_policy_retention_preserves_best_inputs_and_only_two_numbered_exports(tmp_path):
    for name in ("round-0000", "round-0001", "round-0002", "round-0003", "best_adapter", "round-unrelated"):
        (tmp_path / name).mkdir()
    training.retain_latest_policies(tmp_path)
    assert (tmp_path / "best_adapter").exists() and (tmp_path / "round-unrelated").exists()
    assert (tmp_path / "round-0003").exists()
    assert not (tmp_path / "round-0000").exists()
    assert (tmp_path / "round-0002").exists()


def test_wall_budget_and_validation_patience_request_save_and_honest_stop(tmp_path):
    config = configuration(tmp_path)
    Path(config["output_dir"]).mkdir()
    current = [0.0]
    budget = training.WallBudget(1000, 180, clock=lambda: current[0])
    controller = training.ValidationControl(config, {}, [], None, budget)
    controller.no_improvement = 4
    controller.history = [{"step": 0}]
    controller.best_metric, controller.best_step = 0.2, 0
    controller.last_validation_seconds = 900
    current[0] = 900
    result = controller.on_step_end(
        None, SimpleNamespace(global_step=64), SimpleNamespace(should_training_stop=False, should_save=False)
    )
    assert result.should_training_stop and result.should_save
    assert controller.stop_reason == "checkpoint_validation_patience"
    assert controller.skipped_validations == [64]
    controller.no_improvement = 0
    controller.stop_reason = None
    controller.on_step_end(None, SimpleNamespace(global_step=68), result)
    assert controller.stop_reason == "arm_wall_budget"


def test_terminal_validation_is_reserved_but_never_forced_beyond_budget(tmp_path):
    config = configuration(tmp_path)
    current = [0.0]
    budget = training.WallBudget(2000, 180, clock=lambda: current[0])
    controller = training.ValidationControl(config, {}, [], None, budget)
    controller.history = [{"step": 0}]
    controller.last_validation_seconds = 300
    assert controller.terminal_validation_due(20)
    assert not controller.terminal_validation_due(0)
    controller.history.append({"step": 20})
    assert not controller.terminal_validation_due(20)
    current[0] = 1500
    assert not controller.terminal_validation_due(24)


def test_factorial_config_runs_real_stock_grpo_with_fresh_policy_updates(tmp_path, monkeypatch):
    # Reuse the existing meaningful tiny-model experiment with the new production
    # argument factory. It verifies 16 real updates and fresh requests at 0/4/8/12.
    monkeypatch.setattr(pilot_tests.training, "trainer_config_values", training.trainer_config_values)
    pilot_tests.test_cpu_stock_grpo_updates_weights_and_requests_fresh_samples_after_updates(tmp_path)


@pytest.fixture(params=[
    ("Qwen/Qwen3-14B", "grpo_only"),
    ("Qwen/Qwen3-32B", "grpo_only"),
    ("Qwen/Qwen3-14B", "sft_grpo"),
])
def initial_validation_run(tmp_path, monkeypatch, request):
    """Exercise the factorial lifecycle with actual CPU LoRA, tokenizer, and GRPOTrainer."""
    torch.set_num_threads(1)
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "</think>": 3, "q": 4}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        additional_special_tokens=["</think>"],
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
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
        )
    )
    model_name, cell = request.param
    config = configuration(tmp_path, cell=cell, model=model_name)
    model.name_or_path = config["model"]
    model.config._name_or_path = config["model"]
    config["max_steps"] = config["min_steps"] = 4
    if config["initial_adapter"]:
        adapter_base = GPT2LMHeadModel(model.config)
        adapter_base.name_or_path = config["model"]
        adapter = get_peft_model(
            adapter_base,
            LoraConfig(
                task_type="CAUSAL_LM", r=128, lora_alpha=32,
                target_modules=["c_attn"], revision=config["revision"],
            ),
        )
        training.export_policy(adapter, Path(config["initial_adapter"]), config, 0, {})
    for name in ("dataset", "protocol"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text("{}")
    Path(config["train_file"]).write_text("{}\n")
    config_path = tmp_path / "training.yaml"
    config_path.write_text(yaml.safe_dump(config))
    rows = [
        {
            "id": f"train-{index}",
            "task_id": f"train-{index}",
            "task_partition": "train",
            "prompt": [{"role": "user", "content": f"q {index}"}],
        }
        for index in range(4)
    ]
    validation = [{**rows[0], "id": "checkpoint", "task_id": "checkpoint", "task_partition": "validation"}]
    protocol = {
        "model": config["model"], "revision": config["revision"],
        "protocol": {"seed": config["seed"], "stage_seeds": {"checkpoint": 17}},
    }
    argument_factory = training.trainer_config_values

    def cpu_arguments(values):
        return {
            **argument_factory(values),
            "use_cpu": True,
            "bf16": False,
            "gradient_checkpointing": False,
            "disable_tqdm": True,
        }

    def load_tokenizer(name, *, revision, padding_side):
        assert (name, revision, padding_side) == (config["model"], config["revision"], "left")
        return tokenizer

    def load_model(name, *, revision, **kwargs):
        assert (name, revision) == (config["model"], config["revision"])
        return model

    monkeypatch.setattr(training, "trainer_config_values", cpu_arguments)
    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(training.AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(training, "TARGET_MODULES", ["c_attn"])
    monkeypatch.setattr(training, "configure_float32_matmul_precision", lambda: None)
    monkeypatch.setattr(training, "finalize_loaded_model", lambda model: None)
    monkeypatch.setattr(training.matrix_factorial_protocol, "load_protocol", lambda *args: protocol)
    monkeypatch.setattr(
        training.matrix_factorial_protocol,
        "load_protocol_rows",
        lambda *args, stage: rows if stage == "train" else validation,
    )
    monkeypatch.setattr(pilot_tests.training, "MatrixReward", lambda *args: SimpleNamespace())
    return config_path, Path(config["output_dir"])


@pytest.mark.parametrize("evidence_write_fails", [False, True])
def test_initial_validation_cancellation_preserves_cause_and_never_returns_success(
    initial_validation_run, monkeypatch, evidence_write_fails
):
    config_path, output = initial_validation_run
    config = yaml.safe_load(config_path.read_text())
    error = asyncio.CancelledError("worker interrupted during validation")
    requests = []
    atomic_json = training.atomic_json

    def write(path, value):
        if evidence_write_fails and path.name == "training_interruption.json":
            raise OSError("evidence storage unavailable")
        return atomic_json(path, value)

    def remote(request):
        requests.append(request)
        rollouts.verify_policy(
            Path(request["adapter_path"]), request["model"], request["revision"], request["adapter_files_sha256"]
        )
        raise error

    monkeypatch.setattr(training, "atomic_json", write)
    with pytest.raises(asyncio.CancelledError) as caught:
        training.run_training(config_path, remote)
    assert caught.value is error
    assert len(requests) == 1 and requests[0]["round"] == "checkpoint-0"
    assert (requests[0]["model"], requests[0]["revision"]) == (config["model"], config["revision"])
    assert requests[0]["tasks"][0]["id"] == "checkpoint"
    assert not (output / "training_result.json").exists()
    assert not (output / "last_adapter").exists()
    if not evidence_write_fails:
        record = json.loads((output / "training_interruption.json").read_text())
        assert record["phase"] == "checkpoint_validation" and record["step"] == 0
        assert record["cell"] == config["cell"] and record["completed"] is False
        assert record["type"] == "CancelledError" and record["message"] == str(error)
        assert "control.evaluate(0)" in record["traceback"] and "CancelledError" in record["traceback"]


def test_initial_validation_exception_retains_failure_and_exports_unchanged_policy(initial_validation_run):
    config_path, output = initial_validation_run
    config = yaml.safe_load(config_path.read_text())

    def remote(request):
        assert request["round"] == "checkpoint-0"
        raise RuntimeError("sampler unavailable")

    result = training.run_training(config_path, remote)
    assert (result["model"], result["revision"]) == (config["model"], config["revision"])
    assert result["completed"] is False and result["optimizer_steps"] == 0
    assert result["stop_reason"] == "training_failure" and not result["last_weights_changed"]
    assert result["best_adapter_path"] is None
    assert not (output / "training_interruption.json").exists()
    failure = json.loads((output / "training_failure.json").read_text())
    assert failure["type"] == "RuntimeError" and failure["message"] == "sampler unavailable"
    assert "control.evaluate(0)" in failure["traceback"]
    assert json.loads((output / "status.json").read_text())["phase"] == "failed"
    rollouts.verify_policy(Path(result["last_adapter_path"]), config["model"], config["revision"])
    provenance = json.loads((Path(result["last_adapter_path"]) / "policy_provenance.json").read_text())
    assert (provenance["model"], provenance["revision"]) == (config["model"], config["revision"])
    assert provenance["initial_adapter"] == config["initial_adapter"]
    if config["initial_adapter"]:
        assert provenance["initial_adapter_files_sha256"]


def test_protocol_model_mismatch_fails_before_loading_weights(initial_validation_run):
    config_path, output = initial_validation_run
    config = yaml.safe_load(config_path.read_text())
    model = next(name for name in MODEL_REVISIONS if name != config["model"])
    config_path.write_text(yaml.safe_dump({**config, "model": model, "revision": MODEL_REVISIONS[model]}))
    with pytest.raises(ValueError, match="differs from the frozen factorial protocol"):
        training.run_training(config_path, lambda request: pytest.fail("No rollout should start"))
    assert not (output / "training_config.json").exists()
