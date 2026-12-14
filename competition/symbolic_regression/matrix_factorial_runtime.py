"""Bounded factorial GRPO with native TRL loss and separately served fresh rollouts.

Optimizer checkpoints are retained for recovery research. Loading them is not yet
supported by this experiment: exact restoration of the remote rollout buffer has
not been tested, and an untested resume must not silently change the schedule.
"""

import importlib.metadata
import json
import logging
import math
import shutil
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from competition.symbolic_regression import matrix_factorial_protocol
from competition.symbolic_regression.generate_thinking_vllm import atomic_json, file_sha256
from competition.symbolic_regression.matrix_factorial_evaluate import evaluate_rollouts
from competition.symbolic_regression.matrix_grpo_runtime import (
    RolloutBridge,
    TrainingAudit,
    export_policy,
    group_prompts,
    validate_response,
)
from competition.symbolic_regression.matrix_grpo_runtime import (
    trainer_config_values as pilot_config_values,
)
from competition.symbolic_regression.matrix_rollout import policy_files, validate_model_revision, verify_policy
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CONFIG_FIELDS = {
    "model",
    "revision",
    "initial_adapter",
    "dataset_root",
    "protocol_root",
    "train_file",
    "output_dir",
    "cell",
    "seed",
    "max_steps",
    "max_prompt_tokens",
    "max_completion_tokens",
    "learning_rate",
    "validation_interval",
    "early_stopping_patience",
    "min_steps",
    "max_runtime_seconds",
    "export_reserve_seconds",
    "resume_from_checkpoint",
}


def read_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS:
        raise ValueError("Unexpected factorial training configuration fields")
    validate_model_revision(config["model"], config["revision"])
    if config["cell"] not in {"grpo_only", "sft_grpo"}:
        raise ValueError("Only the two GRPO cells can be trained")
    if (config["initial_adapter"] is None) != (config["cell"] == "grpo_only"):
        raise ValueError("The initial adapter does not match the factorial cell")
    if config["resume_from_checkpoint"] is not None:
        raise ValueError("Exact remote-rollout resume is untested; checkpoint loading is disabled")
    if not isinstance(config["max_steps"], int) or not 4 <= config["max_steps"] <= 512 or config["max_steps"] % 4:
        raise ValueError("The step budget must contain complete four-update rounds, up to 512 updates")
    if config["max_prompt_tokens"] != 24576 or config["max_completion_tokens"] != 8192:
        raise ValueError("The frozen factorial token limits have changed")
    if not 0 < config["learning_rate"] <= 5e-6:
        raise ValueError("Learning rate must be positive and at most 5e-6")
    if config["validation_interval"] < 4 or config["validation_interval"] % 4:
        raise ValueError("Validation must occur at complete rollout boundaries")
    if config["early_stopping_patience"] < 1 or not 0 <= config["min_steps"] <= config["max_steps"]:
        raise ValueError("Invalid validation patience or minimum step count")
    if config["export_reserve_seconds"] < 60 or config["max_runtime_seconds"] <= config["export_reserve_seconds"]:
        raise ValueError("The wall budget must reserve time for checkpoint export")
    if Path(config["train_file"]).resolve() != (Path(config["protocol_root"]) / "train.jsonl").resolve():
        raise ValueError("Training must use the frozen factorial prompt protocol")
    return config


def trainer_config_values(config: dict) -> dict:
    values = pilot_config_values(config)
    values.update(max_completion_length=8192, save_steps=16, save_total_limit=2)
    return values


def verify_zero_adapter(model) -> dict:
    """Prove a fresh adapter has zero B matrices and therefore leaves base logits unchanged."""
    a = [(name, value) for name, value in model.named_parameters() if ".lora_A." in name]
    b = [(name, value) for name, value in model.named_parameters() if ".lora_B." in name]
    if not a or len(a) != len(b) or any(torch.count_nonzero(value.detach()).item() != 0 for _, value in b):
        raise ValueError("Fresh LoRA initialization does not preserve the original base policy")
    return {"zero_b_verified": True, "a_matrices": len(a), "b_matrices": len(b)}


def retain_latest_policies(directory: Path, keep: int = 2) -> None:
    """Remove only this run's numbered round exports, never an input or selected adapter."""
    paths = sorted(
        path for path in directory.glob("round-*")
        if path.is_dir() and not path.is_symlink() and path.name.removeprefix("round-").isdigit()
    )
    for path in paths[:-keep]:
        if path.name.removeprefix("round-").isdigit():
            shutil.rmtree(path)


def replace_best(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".pending")
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copytree(source, temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)


class WallBudget:
    def __init__(self, seconds: float, reserve: float, clock=time.monotonic):
        self.clock, self.started, self.seconds, self.reserve = clock, clock(), seconds, reserve

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    def allows(self, estimate: float) -> bool:
        return self.elapsed + max(estimate, 0) + self.reserve < self.seconds


class FactorialBridge(RolloutBridge):
    def rollout(self, prompts: list, trainer) -> dict:
        round_index, step = len(self.rounds), trainer.state.global_step
        if step != round_index * 4:
            raise ValueError("Fresh policy rollouts did not follow four optimizer updates")
        tasks = group_prompts(prompts, self.rows_by_prompt)
        adapter = self.output / "policies" / f"round-{round_index:04d}"
        provenance = export_policy(
            trainer.accelerator.unwrap_model(trainer.model), adapter, self.config, step, self.initial_files
        )
        request = {
            "model": self.config["model"],
            "revision": self.config["revision"],
            "round": round_index,
            "policy_step": step,
            "adapter_path": str(adapter),
            "adapter_files_sha256": policy_files(adapter),
            "tasks": tasks,
            "samples": 8,
            "seed": self.config["seed"] + round_index * 1000,
            "thinking": True,
            "max_new_tokens": 8192,
            "max_prompt_tokens": 24576,
        }
        atomic_json(self.output / f"round-{round_index:03d}-request.json", request)
        started = time.monotonic()
        response = self.remote(request)
        validate_response(request, response, self.tokenizer, self.eos_ids, self.closing_id)
        atomic_json(self.output / f"round-{round_index:03d}-rollouts.json", response)
        self.rounds.append(
            {
                "round": round_index,
                "step": step,
                "tensor_fingerprint": provenance["tensor_fingerprint"],
                "tasks": [task["id"] for task in tasks],
                "rollout_seconds": time.monotonic() - started,
            }
        )
        retain_latest_policies(self.output / "policies")
        return {
            "prompt_ids": response["prompt_ids"],
            "completion_ids": response["completion_ids"],
            "logprobs": response["logprobs"],
            "rollout_round": [round_index] * len(prompts),
        }


class ValidationControl(TrainerCallback):
    def __init__(self, config, protocol, rows, bridge, budget):
        self.config, self.protocol, self.rows, self.bridge, self.budget = config, protocol, rows, bridge, budget
        self.output = Path(config["output_dir"])
        self.trainer = None
        self.best_step, self.best_metric, self.no_improvement = None, -math.inf, 0
        self.history = []
        self.last_validation_seconds = 900.0
        self.last_round_boundary = budget.elapsed
        self.last_round_seconds = 900.0
        self.stop_reason = None
        self.skipped_validations = []
        self.phase = "initializing"

    def status(self, phase: str, step: int) -> None:
        self.phase = phase
        atomic_json(
            self.output / "status.json",
            {
                "phase": phase,
                "step": step,
                "elapsed_seconds": self.budget.elapsed,
                "best_step": self.best_step,
                "best_validation_reward": self.best_metric if self.history else None,
                "stop_reason": self.stop_reason,
                "cell": self.config["cell"],
            },
        )

    def record_interruption(self, error: BaseException, step: int) -> None:
        """Persist cancellation evidence without replacing the original interruption."""
        try:
            atomic_json(
                self.output / "training_interruption.json",
                {
                    "completed": False,
                    "cell": self.config["cell"],
                    "phase": self.phase,
                    "step": step,
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": "".join(traceback.format_exception(error)),
                    "elapsed_seconds": self.budget.elapsed,
                },
            )
        except BaseException:
            logger.exception("Could not persist training interruption evidence")

    def evaluate(self, step: int) -> None:
        self.status("checkpoint_validation", step)
        started = time.monotonic()
        directory = self.output / "validation" / f"step-{step:06d}"
        adapter = directory / "policy"
        export_policy(
            self.trainer.accelerator.unwrap_model(self.trainer.model),
            adapter,
            self.config,
            step,
            self.bridge.initial_files,
        )
        request = {
            "model": self.config["model"],
            "revision": self.config["revision"],
            "round": f"checkpoint-{step}",
            "policy_step": step,
            "adapter_path": str(adapter),
            "adapter_files_sha256": policy_files(adapter),
            "tasks": [{"id": row["id"], "prompt": row["prompt"]} for row in self.rows],
            "samples": 8,
            "seed": self.protocol["protocol"]["stage_seeds"]["checkpoint"],
            "thinking": True,
            "max_new_tokens": 8192,
            "max_prompt_tokens": 24576,
        }
        atomic_json(directory / "request.json", request)
        response = self.bridge.remote(request)
        validate_response(request, response, self.bridge.tokenizer, self.bridge.eos_ids, self.bridge.closing_id)
        atomic_json(directory / "rollouts.json", response)
        summary = evaluate_rollouts(
            Path(self.config["dataset_root"]),
            Path(self.config["protocol_root"]),
            response,
            directory,
            stage="checkpoint",
            cell=self.config["cell"],
        )
        metric = float(summary["all_tasks"]["mean_all8_valid_reward"])
        if not math.isfinite(metric):
            raise ValueError("Non-finite checkpoint validation reward")
        improved = self.best_step is None or metric > self.best_metric
        if improved:
            replace_best(adapter, self.output / "best_adapter")
            self.best_step, self.best_metric, self.no_improvement = step, metric, 0
        else:
            self.no_improvement += 1
        self.last_validation_seconds = time.monotonic() - started
        record = {
            "step": step,
            "mean_all8_valid_reward": metric,
            "selected_best_step": self.best_step,
            "best_validation_reward": self.best_metric,
            "improved": improved,
            "consecutive_nonimprovements": self.no_improvement,
            "elapsed_seconds": self.budget.elapsed,
            "validation_seconds": self.last_validation_seconds,
            "seed": request["seed"],
            "test_rows_scored": False,
            "summary": summary["all_tasks"],
        }
        self.history.append(record)
        with (self.output / "validation_history.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        shutil.rmtree(adapter)
        self.status("training", step)
        logger.info("MATRIX_FACTORIAL_VALIDATION step=%d reward=%.8f best_step=%d", step, metric, self.best_step)

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step % 4:
            return control
        self.last_round_seconds = max(self.budget.elapsed - self.last_round_boundary, 1.0)
        self.last_round_boundary = self.budget.elapsed
        if step % self.config["validation_interval"] == 0:
            if self.budget.allows(self.last_validation_seconds * 1.25):
                self.evaluate(step)
            else:
                self.skipped_validations.append(step)
        if step >= self.config["min_steps"] and self.no_improvement >= self.config["early_stopping_patience"]:
            self.stop_reason = "checkpoint_validation_patience"
        elif not self.budget.allows(self.last_round_seconds * 1.25 + self.last_validation_seconds * 1.25):
            self.stop_reason = "arm_wall_budget"
        elif step >= self.config["max_steps"]:
            self.stop_reason = "maximum_optimizer_steps"
        if self.stop_reason:
            control.should_training_stop = True
            control.should_save = True
        self.status("stopping" if self.stop_reason else "training", step)
        return control

    def terminal_validation_due(self, step: int) -> bool:
        """Reserve a measured validation pass without forcing it past the wall cap."""
        already_validated = bool(self.history and self.history[-1]["step"] == step)
        return step > 0 and not already_validated and self.budget.allows(self.last_validation_seconds * 1.1)


def run_training(config_path: Path, rollout: Callable[[dict], dict]) -> dict:
    config = read_config(Path(config_path))
    budget = WallBudget(config["max_runtime_seconds"], config["export_reserve_seconds"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_config.json").exists():
        raise FileExistsError("Refusing to overwrite an existing factorial training arm")
    if importlib.metadata.version("trl") != "1.14.2":
        raise ValueError("Use the pinned Halo 1.3.0 image with TRL 1.14.2")
    dataset_root, protocol_root = Path(config["dataset_root"]), Path(config["protocol_root"])
    protocol = matrix_factorial_protocol.load_protocol(dataset_root, protocol_root)
    if (config["model"], config["revision"]) != (protocol["model"], protocol["revision"]):
        raise ValueError("Training model revision differs from the frozen factorial protocol")
    if config["seed"] != protocol["protocol"]["seed"]:
        raise ValueError("Training seed differs from the frozen factorial protocol")
    rows = matrix_factorial_protocol.load_protocol_rows(dataset_root, protocol_root, stage="train")
    validation_rows = matrix_factorial_protocol.load_protocol_rows(dataset_root, protocol_root, stage="checkpoint")
    initial_files = (
        verify_policy(Path(config["initial_adapter"]), config["model"], config["revision"])
        if config["initial_adapter"] else {}
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    lengths = [
        len(
            tokenizer.encode(
                tokenizer.apply_chat_template(
                    row["prompt"],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                ),
                add_special_tokens=False,
            )
        )
        for row in rows + validation_rows
    ]
    if max(lengths) > config["max_prompt_tokens"]:
        raise ValueError("A complete matrix exceeds the prompt budget; truncation is forbidden")
    arguments = GRPOConfig(**trainer_config_values(config))
    atomic_json(
        output / "training_config.json",
        {
            **config,
            "trainer_arguments": arguments.to_dict(),
            "thinking": True,
            "objective": "stock TRL clipped GRPO; group reward normalization; per-completion mean; beta=0",
            "external_engine_importance_correction": False,
            "old_policy": "training model scores each fresh batch before its four optimizer updates",
            "rollout_engine": "separate vLLM 0.32.0; bf16 native LoRA",
            "fresh_rounds_max": config["max_steps"] // 4,
            "samples_per_group": 8,
            "groups_per_round": 4,
            "stop_after_consecutive_zero_variance_rounds": 2,
            "initial_adapter_files_sha256": initial_files,
            "train_sha256": file_sha256(Path(config["train_file"])),
            "protocol_manifest_sha256": file_sha256(protocol_root / "manifest.json"),
            "dataset_manifest_sha256": file_sha256(dataset_root / "manifest.json"),
            "source_sha256": {
                path.name: file_sha256(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("matrix_factorial_rollout.py"),
                    Path(__file__).with_name("matrix_factorial_protocol.py"),
                    Path(__file__).with_name("matrix_factorial_evaluate.py"),
                    Path(__file__).with_name("matrix_grpo_runtime.py"),
                    Path(__file__).with_name("matrix_reward.py"),
                )
            },
            "prompt_tokens_min": min(lengths),
            "prompt_tokens_max": max(lengths),
            "checkpoint_resume_tested": False,
            "checkpoint_save_steps": 16,
            "packages": {
                name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft", "halo")
            },
        },
    )
    set_seed(config["seed"])
    configure_float32_matmul_precision()
    base = AutoModelForCausalLM.from_pretrained(
        config["model"],
        revision=config["revision"],
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    if config["initial_adapter"]:
        model = PeftModel.from_pretrained(base, config["initial_adapter"], is_trainable=True)
        initialization = {"zero_b_verified": False, "continued_numeracy_adapter": True}
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=128,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=TARGET_MODULES,
                bias="none",
                revision=config["revision"],
            ),
        )
        initialization = verify_zero_adapter(model)
    finalize_loaded_model(model)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id not in eos_ids:
        raise ValueError("Pinned model and tokenizer disagree on EOS")
    bridge = FactorialBridge(config, rows, tokenizer, eos_ids, rollout, initial_files)
    audit = TrainingAudit(output)
    control = ValidationControl(config, protocol, validation_rows, bridge, budget)
    trainer = GRPOTrainer(
        model=model,
        args=arguments,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        reward_funcs=bridge.reward,
        rollout_func=bridge.rollout,
        callbacks=[audit, control],
    )
    control.trainer = trainer
    try:
        initial_path = output / "initial_policy"
        initial = export_policy(trainer.accelerator.unwrap_model(trainer.model), initial_path, config, 0, initial_files)
        atomic_json(output / "initial_weights.json", {**initial, **initialization})
        failure = None
        try:
            control.evaluate(0)
            shutil.rmtree(initial_path)
            if budget.allows(max(control.last_validation_seconds * 2 / 3, 60) + control.last_validation_seconds * 1.25):
                control.last_round_boundary = budget.elapsed
                trainer.train()
            else:
                control.stop_reason = "arm_wall_budget_before_first_update"
        except Exception as error:
            failure = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
            if str(error).startswith("Stopping after two consecutive rollout rounds"):
                control.stop_reason = "two_consecutive_rounds_without_reward_variation"
            else:
                control.stop_reason = "training_failure"
            atomic_json(output / "training_failure.json", failure)
        if control.stop_reason != "training_failure" and control.terminal_validation_due(trainer.state.global_step):
            try:
                control.evaluate(trainer.state.global_step)
            except Exception as error:
                failure = {
                    "type": type(error).__name__,
                    "message": str(error),
                    "phase": "terminal_validation",
                    "traceback": traceback.format_exc(),
                }
                atomic_json(output / "terminal_validation_failure.json", failure)
        control.status("exporting", trainer.state.global_step)
        trainer.save_state()
        # Public Trainer.save_state omits optimizer/RNG. Stock checkpoint saving retains both.
        checkpoint = Path(arguments.output_dir) / f"checkpoint-{trainer.state.global_step}"
        if trainer.state.global_step > 0 and not (checkpoint / "optimizer.pt").exists():
            trainer._save_checkpoint(trainer.model, trial=None)
        last_path = output / "last_adapter"
        last = export_policy(
            trainer.accelerator.unwrap_model(trainer.model), last_path, config, trainer.state.global_step, initial_files
        )
        changed = initial["tensor_fingerprint"]["sha256"] != last["tensor_fingerprint"]["sha256"]
        completed = (
            trainer.state.global_step > 0
            and audit.positive_gradients > 0
            and bridge.mixed_groups > 0
            and changed
            and control.best_step is not None
            and control.stop_reason != "training_failure"
        )
        result = {
            "completed": completed,
            "cell": config["cell"],
            "model": config["model"],
            "revision": config["revision"],
            "optimizer_steps": trainer.state.global_step,
            "actual_updates": trainer.state.global_step,
            "stop_reason": control.stop_reason or "maximum_optimizer_steps",
            "failure": failure,
            "best_adapter_path": str(output / "best_adapter") if control.best_step is not None else None,
            "best_step": control.best_step,
            "best_validation_reward": control.best_metric if control.history else None,
            "selected_initial_policy": control.best_step == 0,
            "last_adapter_path": str(last_path),
            "last_weights_changed": changed,
            "last_validated": bool(control.history and control.history[-1]["step"] == trainer.state.global_step),
            "last_validation_step": control.history[-1]["step"] if control.history else None,
            "skipped_validation_steps": control.skipped_validations,
            "fresh_rollout_rounds": len(bridge.rounds),
            "mixed_reward_groups": bridge.mixed_groups,
            "positive_gradient_steps": audit.positive_gradients,
            "policy_versions": bridge.rounds,
            "initial_tensor_fingerprint": initial["tensor_fingerprint"],
            "last_tensor_fingerprint": last["tensor_fingerprint"],
            "unique_generated_structures": len(bridge.seen_structures),
            "distinct_training_tasks_sampled": len({task for record in bridge.rounds for task in record["tasks"]}),
            "held_out_used_for_training": False,
            "checkpoint_test_rows_scored": False,
            "elapsed_seconds": budget.elapsed,
            "convergence_claim": False,
            "checkpoint_resume_tested": False,
            "latest_optimizer_checkpoint": str(checkpoint) if checkpoint.exists() else None,
        }
        atomic_json(output / "training_result.json", result)
        control.status("completed" if completed else "failed", trainer.state.global_step)
        return result
    except BaseException as error:
        if not isinstance(error, Exception):
            control.record_interruption(error, trainer.state.global_step)
        raise
