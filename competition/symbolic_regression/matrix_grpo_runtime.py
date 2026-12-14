"""Clipped GRPO with fresh, versioned remote rollouts for matrix-only regression.

The stock TRL trainer owns advantages, old-policy scoring, clipping, and optimizer
updates. Its rollout_func extension supplies raw tokens from a separate vLLM
worker; no loss implementation or Halo core module is replaced.
"""

import hashlib
import importlib.metadata
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from datasets import Dataset
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from competition.symbolic_regression import matrix_tasks
from competition.symbolic_regression.generate_thinking_vllm import atomic_json, completion_row, file_sha256
from competition.symbolic_regression.matrix_reward import MatrixReward
from competition.symbolic_regression.matrix_rollout import policy_files, validate_model_revision, verify_policy
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

CONFIG_FIELDS = {
    "model",
    "revision",
    "initial_adapter",
    "dataset_root",
    "train_file",
    "output_dir",
    "seed",
    "max_steps",
    "max_prompt_tokens",
    "max_completion_tokens",
    "learning_rate",
}
SAMPLES = 8
PROMPTS_PER_ROUND = 4
UPDATES_PER_ROUND = 4


def read_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS:
        raise ValueError("Unexpected configuration fields")
    validate_model_revision(config["model"], config["revision"])
    if (
        config["max_steps"] not in {4, 8, 12, 16}
        or config["max_prompt_tokens"] != 24576
        or config["max_completion_tokens"] != 4096
    ):
        raise ValueError("Pilot requires complete four-update rounds, at most16 steps, and frozen token caps")
    if not 0 < config["learning_rate"] <= 5e-6:
        raise ValueError("Pilot learning rate must be positive and at most5e-6")
    if Path(config["train_file"]).resolve() != (Path(config["dataset_root"]) / "train.jsonl").resolve():
        raise ValueError("Training file must be the manifest-verified train partition")
    return config


def trainer_config_values(config: dict) -> dict:
    return {
        "output_dir": str(Path(config["output_dir"]) / "checkpoints"),
        "max_steps": config["max_steps"],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "steps_per_generation": 32,
        "num_generations": 8,
        "num_iterations": 1,
        "learning_rate": config["learning_rate"],
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "beta": 0.0,
        "loss_type": "grpo",
        "epsilon": 0.2,
        "scale_rewards": "group",
        "disable_dropout": True,
        "max_completion_length": 4096,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "chat_template_kwargs": {"enable_thinking": True},
        "mask_truncated_completions": True,
        "use_vllm": False,
        "vllm_importance_sampling_correction": False,
        "use_liger_kernel": False,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": 4,
        "save_total_limit": 1,
        "save_only_model": False,
        "logging_steps": 1,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,
        "log_completions": False,
        "report_to": "none",
        "seed": config["seed"],
        "data_seed": config["seed"],
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
    }


def trainer_config(config: dict) -> GRPOConfig:
    return GRPOConfig(**trainer_config_values(config))


def tensor_fingerprint(adapter: Path) -> dict:
    digest, count = hashlib.sha256(), 0
    for path in sorted(adapter.glob("adapter_model*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in sorted(source.keys()):
                value = source.get_tensor(name).contiguous()
                digest.update(name.encode())
                digest.update(str(value.dtype).encode())
                digest.update(str(tuple(value.shape)).encode())
                digest.update(value.view(torch.uint8).numpy().tobytes())
                count += value.numel()
    if count == 0:
        raise ValueError("Policy export contains no adapter tensors")
    return {"sha256": digest.hexdigest(), "parameters": count}


def export_policy(model, destination: Path, config: dict, step: int, initial_files: dict) -> dict:
    validate_model_revision(config["model"], config["revision"])
    if destination.exists():
        raise FileExistsError(destination)
    model.save_pretrained(destination, safe_serialization=True, selected_adapters=["default"])
    provenance = {
        "model": config["model"],
        "revision": config["revision"],
        "method": "stock TRL clipped GRPO with remote versioned rollouts",
        "policy_step": step,
        "initial_adapter": config["initial_adapter"],
        "initial_adapter_files_sha256": initial_files,
        "files": policy_files(destination),
        "tensor_fingerprint": tensor_fingerprint(destination),
    }
    atomic_json(destination / "policy_provenance.json", provenance)
    verify_policy(destination, config["model"], config["revision"])
    return provenance


def prompt_key(prompt: list[dict]) -> str:
    return hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def group_prompts(prompts: list, rows_by_prompt: dict[str, dict]) -> list[dict]:
    if len(prompts) != SAMPLES * PROMPTS_PER_ROUND:
        raise ValueError("TRL rollout batch must contain four groups of eight repeated prompts")
    tasks = []
    for offset in range(0, len(prompts), SAMPLES):
        group = prompts[offset : offset + SAMPLES]
        if any(prompt != group[0] for prompt in group):
            raise ValueError("TRL prompt groups are not contiguous or identical")
        row = rows_by_prompt[prompt_key(group[0])]
        if row["task_partition"] != "train":
            raise ValueError("Held-out task reached the training rollout")
        tasks.append({"id": row["task_id"], "prompt": group[0]})
    if len({task["id"] for task in tasks}) != PROMPTS_PER_ROUND:
        raise ValueError("A rollout round must contain four distinct training matrices")
    return tasks


def validate_response(request: dict, response: dict, tokenizer, eos_ids: set[int], closing_id: int) -> None:
    validate_model_revision(request["model"], request["revision"])
    for key in ("model", "revision", "round", "policy_step", "adapter_path", "adapter_files_sha256"):
        if response.get(key) != request[key]:
            raise ValueError(f"Rollout used a different policy identity: {key}")
    if response.get("eos_token_ids") != sorted(eos_ids) or response.get("thinking_end_token_id") != closing_id:
        raise ValueError("Rollout tokenizer differs from the training tokenizer")
    count = len(request["tasks"]) * SAMPLES
    if any(len(response.get(key, [])) != count for key in ("rows", "prompt_ids", "completion_ids", "logprobs")):
        raise ValueError("Rollout response does not cover the requested groups")
    for index, row in enumerate(response["rows"]):
        task = request["tasks"][index // SAMPLES]
        prompt = tokenizer.apply_chat_template(
            task["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        expected_prompt = tokenizer.encode(prompt, add_special_tokens=False)
        if response["prompt_ids"][index] != expected_prompt or len(expected_prompt) > request["max_prompt_tokens"]:
            raise ValueError("Rollout truncated or changed the full numerical matrix prompt")
        tokens, logprobs = response["completion_ids"][index], response["logprobs"][index]
        if (
            tokens != row["token_ids"]
            or len(logprobs) != len(tokens)
            or not all(math.isfinite(value) for value in logprobs)
        ):
            raise ValueError("Rollout tokens and sampled log probabilities disagree")
        native = SimpleNamespace(
            token_ids=tokens,
            index=index % SAMPLES,
            finish_reason=row["engine_finish_reason"],
            stop_reason=row["engine_stop_reason"],
        )
        expected = completion_row(
            tokenizer,
            native,
            {"id": task["id"], "slug": task["id"]},
            len(expected_prompt),
            request["seed"] + index // SAMPLES,
            closing_id,
            eos_ids,
            request["max_new_tokens"],
        )
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError("Rollout completion metadata disagrees with its raw tokens")


class TrainingAudit(TrainerCallback):
    def __init__(self, output: Path):
        self.output = output
        self.positive_gradients = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        record = {"step": state.global_step, **(logs or {})}
        gradient = record.get("grad_norm")
        if gradient is not None:
            if not math.isfinite(float(gradient)):
                raise ValueError("Non-finite policy gradient")
            self.positive_gradients += int(gradient > 0)
        with (self.output / "step_metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        logger.info("MATRIX_GRPO_UPDATE step=%d", state.global_step)


def require_learning_signal(reward_rounds: list[dict], output: Path) -> None:
    if len(reward_rounds) >= 2 and all(record["mixed_groups"] == 0 for record in reward_rounds[-2:]):
        atomic_json(
            output / "training_result.json",
            {
                "completed": False,
                "stop_reason": "two_consecutive_rounds_without_reward_variation",
                "fresh_rollout_rounds": len(reward_rounds),
                "mixed_reward_groups": sum(record["mixed_groups"] for record in reward_rounds),
                "convergence_claim": False,
            },
        )
        raise RuntimeError("Stopping after two consecutive rollout rounds without group-relative learning signal")


class RolloutBridge:
    def __init__(
        self, config: dict, rows: list[dict], tokenizer, eos_ids: set[int], remote: Callable, initial_files: dict
    ):
        self.config, self.tokenizer, self.eos_ids, self.remote = config, tokenizer, eos_ids, remote
        self.output = Path(config["output_dir"])
        self.rows_by_prompt = {prompt_key(row["prompt"]): row for row in rows}
        if len(self.rows_by_prompt) != len(rows):
            raise ValueError("Training matrices have duplicate prompt contents")
        close_ids = tokenizer.encode("</think>", add_special_tokens=False)
        if len(close_ids) != 1 or tokenizer.decode(close_ids, skip_special_tokens=False) != "</think>":
            raise ValueError("Tokenizer must represent </think> as one verified token")
        self.closing_id = close_ids[0]
        self.initial_files = initial_files
        self.rounds, self.reward_rounds, self.mixed_groups = [], [], 0
        self.scorer = MatrixReward(Path(config["dataset_root"]))
        self.seen_structures = set()

    def rollout(self, prompts: list, trainer) -> dict:
        round_index = len(self.rounds)
        if trainer.state.global_step != round_index * UPDATES_PER_ROUND:
            raise ValueError("Fresh rollouts did not follow the scheduled optimizer updates")
        tasks = group_prompts(prompts, self.rows_by_prompt)
        adapter = self.output / "policies" / f"round-{round_index:03d}"
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        provenance = export_policy(unwrapped, adapter, self.config, trainer.state.global_step, self.initial_files)
        request = {
            "model": self.config["model"],
            "revision": self.config["revision"],
            "round": round_index,
            "policy_step": trainer.state.global_step,
            "adapter_path": str(adapter),
            "adapter_files_sha256": policy_files(adapter),
            "tasks": tasks,
            "samples": SAMPLES,
            "seed": self.config["seed"] + round_index * 1000,
            "thinking": True,
            "max_new_tokens": 4096,
            "max_prompt_tokens": 24576,
        }
        atomic_json(self.output / f"round-{round_index:03d}-request.json", request)
        response = self.remote(request)
        validate_response(request, response, self.tokenizer, self.eos_ids, self.closing_id)
        atomic_json(self.output / f"round-{round_index:03d}-rollouts.json", response)
        self.rounds.append(
            {
                "round": round_index,
                "step": trainer.state.global_step,
                "tensor_fingerprint": provenance["tensor_fingerprint"],
                "tasks": [task["id"] for task in tasks],
            }
        )
        return {
            "prompt_ids": response["prompt_ids"],
            "completion_ids": response["completion_ids"],
            "logprobs": response["logprobs"],
            "rollout_round": [round_index] * len(prompts),
        }

    def reward(self, completions, completion_ids, task_id, task_partition, rollout_round, **kwargs) -> list[float]:
        if len(completion_ids) != 32 or len(set(rollout_round)) != 1:
            raise ValueError("Rewards must cover exactly one complete fresh rollout round")
        if any(partition != "train" for partition in task_partition):
            raise ValueError("Held-out tasks are forbidden in the training reward")
        round_index = rollout_round[0]
        if round_index != len(self.reward_rounds):
            raise ValueError("A rollout round was scored more than once or out of order")
        records = []
        for identifier, tokens in zip(task_id, completion_ids, strict=True):
            terminated = bool(tokens) and tokens[-1] in self.eos_ids
            content = tokens[:-1] if terminated else tokens
            closed = self.closing_id in content
            if terminated and closed:
                final_answer = self.tokenizer.decode(
                    content[content.index(self.closing_id) + 1 :], skip_special_tokens=False
                )
                record = self.scorer.score(final_answer, identifier, for_training=True)
            else:
                record = {
                    "task_id": identifier,
                    "valid": False,
                    "reward": 0.0,
                    "status": "truncated" if not terminated else "unclosed_thinking",
                }
            records.append({**record, "thinking_closed": closed, "truncated": not terminated})
        rewards = [float(record["reward"]) for record in records]
        if not all(math.isfinite(value) for value in rewards):
            raise ValueError("Non-finite symbolic regression reward")
        mixed = sum(max(rewards[i : i + 8]) - min(rewards[i : i + 8]) > 1e-8 for i in range(0, 32, 8))
        structures = {
            record["structural_key"] for record in records if record.get("valid") and record.get("structural_key")
        }
        summary = {
            "round": round_index,
            "groups": 4,
            "mixed_groups": mixed,
            "rewards": rewards,
            "valid": sum(record["valid"] for record in records),
            "truncated": sum(record["truncated"] for record in records),
            "new_structures": len(structures - self.seen_structures),
            "records": records,
        }
        self.seen_structures.update(structures)
        self.mixed_groups += mixed
        self.reward_rounds.append(summary)
        atomic_json(self.output / f"round-{round_index:03d}-rewards.json", summary)
        logger.info(
            "MATRIX_GRPO_REWARDS round=%d mixed_groups=%d valid=%d truncated=%d",
            round_index,
            mixed,
            summary["valid"],
            summary["truncated"],
        )
        require_learning_signal(self.reward_rounds, self.output)
        return rewards


def run_training(config_path: Path, rollout: Callable[[dict], dict]) -> dict:
    config = read_config(Path(config_path))
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_config.json").exists():
        raise FileExistsError("Refusing to overwrite an existing GRPO run")
    if importlib.metadata.version("trl") != "1.14.2":
        raise ValueError("Use the pinned Halo1.3.0 training image with TRL1.14.2")
    rows = matrix_tasks.load_rows(Path(config["dataset_root"]), "train")
    initial_files = verify_policy(Path(config["initial_adapter"]), config["model"], config["revision"])
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prompt_lengths = [
        len(
            tokenizer.encode(
                tokenizer.apply_chat_template(
                    row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=True
                ),
                add_special_tokens=False,
            )
        )
        for row in rows
    ]
    if max(prompt_lengths) > config["max_prompt_tokens"]:
        raise ValueError("Full144-row matrix exceeds the prompt cap; no truncation allowed")
    arguments = trainer_config(config)
    record = {
        **config,
        "trainer_arguments": arguments.to_dict(),
        "thinking": True,
        "objective": "stock TRL clipped token-ratio GRPO; per-completion mean; group reward normalization; beta=0",
        "rollout_engine": "separate vllm0.32.0 native LoRA, bf16 adapter computation",
        "external_engine_importance_correction": False,
        "old_policy": "training model scores each fresh batch before its four optimizer updates",
        "fresh_rounds": config["max_steps"] // 4,
        "samples_per_group": 8,
        "groups_per_round": 4,
        "stop_after_consecutive_zero_variance_rounds": 2,
        "initial_adapter_files_sha256": initial_files,
        "train_sha256": file_sha256(Path(config["train_file"])),
        "dataset_manifest_sha256": file_sha256(Path(config["dataset_root"]) / "manifest.json"),
        "source_sha256": {
            path.name: file_sha256(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("matrix_rollout.py"),
                Path(matrix_tasks.__file__),
                Path(__file__).with_name("matrix_reward.py"),
            )
        },
        "prompt_tokens_min": min(prompt_lengths),
        "prompt_tokens_max": max(prompt_lengths),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft", "halo")
        },
    }
    atomic_json(output / "training_config.json", record)
    set_seed(config["seed"])
    configure_float32_matmul_precision()
    base = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["revision"], dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, config["initial_adapter"], is_trainable=True)
    finalize_loaded_model(model)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id not in eos_ids:
        raise ValueError("Model and tokenizer disagree on EOS")
    bridge = RolloutBridge(config, rows, tokenizer, eos_ids, rollout, initial_files)
    audit = TrainingAudit(output)
    trainer = GRPOTrainer(
        model=model,
        args=arguments,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        reward_funcs=bridge.reward,
        rollout_func=bridge.rollout,
        callbacks=[audit],
    )
    trainer.train()
    trainer.save_state()
    final_path = output / "adapter"
    final = export_policy(
        trainer.accelerator.unwrap_model(trainer.model), final_path, config, trainer.state.global_step, initial_files
    )
    first = bridge.rounds[0]["tensor_fingerprint"] if bridge.rounds else None
    changed = first is not None and final["tensor_fingerprint"]["sha256"] != first["sha256"]
    expected_rounds = config["max_steps"] // UPDATES_PER_ROUND
    completed = (
        trainer.state.global_step == config["max_steps"]
        and len(bridge.rounds) == expected_rounds
        and len(bridge.reward_rounds) == expected_rounds
        and bridge.mixed_groups > 0
        and audit.positive_gradients > 0
        and changed
    )
    result = {
        "completed": completed,
        "model": config["model"],
        "revision": config["revision"],
        "optimizer_steps": trainer.state.global_step,
        "fresh_rollout_rounds": len(bridge.rounds),
        "mixed_reward_groups": bridge.mixed_groups,
        "positive_gradient_steps": audit.positive_gradients,
        "adapter_weights_changed": changed,
        "initial_tensor_fingerprint": first,
        "final_tensor_fingerprint": final["tensor_fingerprint"],
        "adapter_path": str(final_path),
        "policy_versions": bridge.rounds,
        "unique_generated_structures": len(bridge.seen_structures),
        "distinct_training_tasks_sampled": len({task for version in bridge.rounds for task in version["tasks"]}),
        "held_out_used_for_training": False,
        "convergence_claim": False,
    }
    atomic_json(output / "training_result.json", result)
    if not completed:
        raise RuntimeError("GRPO pilot failed the update, reward-variation, or policy-change validation")
    return result
