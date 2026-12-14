"""Controlled Number Cookbook SFT with fixed-probe convergence monitoring on Modal.

Both model sizes start from pinned base weights. Training sees only train.jsonl;
validation selects the exported adapter. The separate evaluate command is used
once after selection for heldout results. The original one-epoch pilot is unchanged.
"""

import argparse
import contextlib
import datetime
import importlib.metadata
import json
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from competition.symbolic_regression import numeracy_data
from competition.symbolic_regression.sft_train import (
    adapter_fingerprint,
    encode_supervised_row,
    load_training_rows,
    sha256_file,
)
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

MODEL_REVISIONS = {
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}
EVAL_STEPS = 64
PROBE_ROWS = 256
CRITERION = {
    "minimum_epochs": 4,
    "window_points": 4,
    "consecutive_windows": 2,
    "relative_range": 0.005,
    "absolute_range_floor": 0.0005,
    "absolute_slope": 0.001,
}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_json(path: Path, value: dict) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def window_stability(points: list[dict]) -> dict:
    if len(points) != CRITERION["window_points"]:
        return {"qualifies": False}
    xs = [float(point["epoch"]) for point in points]
    ys = [float(point["train_probe_loss"]) for point in points]
    if any(not math.isfinite(value) or value < 0 for value in ys):
        raise ValueError("Fixed-probe losses must be finite and nonnegative")
    xmean, ymean = sum(xs) / len(xs), sum(ys) / len(ys)
    denominator = sum((x - xmean) ** 2 for x in xs)
    if denominator == 0:
        raise ValueError("Convergence points must span distinct epochs")
    slope = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys, strict=True)) / denominator
    spread = max(ys) - min(ys)
    threshold = max(CRITERION["absolute_range_floor"], CRITERION["relative_range"] * ymean)
    return {
        "qualifies": xs[-1] >= CRITERION["minimum_epochs"]
        and spread <= threshold
        and abs(slope) <= CRITERION["absolute_slope"],
        "first_epoch": xs[0],
        "last_epoch": xs[-1],
        "mean_loss": ymean,
        "range": spread,
        "range_threshold": threshold,
        "slope": slope,
    }


def convergence_status(history: list[dict]) -> dict:
    epoch_points = [row for row in history if row["step"] > 0]
    windows = [window_stability(epoch_points[-4:]), window_stability(epoch_points[-5:-1])]
    converged = len(epoch_points) >= 5 and all(window["qualifies"] for window in windows)
    plateau = False
    if len(history) >= 5:
        old_best = min(row["validation_loss"] for row in history[:-4])
        recent_best = min(row["validation_loss"] for row in history[-4:])
        plateau = old_best - recent_best <= max(0.0005, 0.005 * old_best)
    best = min(row["validation_loss"] for row in history)
    recent = history[-3:]
    overfit = len(recent) == 3 and all(row["validation_loss"] > best + max(0.0005, 0.005 * best) for row in recent)
    overfit = overfit and all(
        a["train_probe_loss"] > b["train_probe_loss"] for a, b in zip(recent, recent[1:], strict=False)
    )
    return {
        "train_converged": converged,
        "validation_plateau": plateau,
        "overfit_warning": overfit,
        "stability_windows": windows,
    }


def fixed_probe(rows: list[dict], seed: int) -> list[dict]:
    if len(rows) < PROBE_ROWS:
        raise ValueError(f"Need at least {PROBE_ROWS} training rows for the fixed probe")
    indices = sorted(random.Random(seed).sample(range(len(rows)), PROBE_ROWS))
    return [rows[index] for index in indices]


@contextlib.contextmanager
def evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.train(was_training)


def token_weighted_loss(model, rows: list[dict], collator, batch_size: int = 4) -> tuple[float, int]:
    total_nll, total_tokens = 0.0, 0
    device = next(model.parameters()).device
    with evaluation_mode(model):
        for start in range(0, len(rows), batch_size):
            batch = {name: value.to(device) for name, value in collator(rows[start : start + batch_size]).items()}
            tokens = int((batch["labels"][:, 1:] != -100).sum().item())
            if tokens == 0:
                raise ValueError("An evaluation batch contains no supervised answer tokens")
            loss = float(model(**batch, use_cache=False).loss.item())
            if not math.isfinite(loss):
                raise ValueError("Evaluation loss is non-finite")
            total_nll += loss * tokens
            total_tokens += tokens
    return total_nll / total_tokens, total_tokens


def greedy_answers(model, tokenizer, rows: list[dict], batch_size: int = 8) -> list[dict]:
    results = []
    device = next(model.parameters()).device
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    eos_ids.add(tokenizer.eos_token_id)
    original_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with evaluation_mode(model):
            for start in range(0, len(rows), batch_size):
                group = rows[start : start + batch_size]
                texts = [
                    tokenizer.apply_chat_template(
                        row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    for row in group
                ]
                inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
                generated = model.generate(
                    **inputs, do_sample=False, max_new_tokens=128, pad_token_id=tokenizer.pad_token_id, use_cache=True
                )
                completions = generated[:, inputs["input_ids"].shape[1] :].tolist()
                for row, ids in zip(group, completions, strict=True):
                    stops = [index for index, token in enumerate(ids) if token in eos_ids]
                    terminated = bool(stops)
                    if terminated:
                        ids = ids[: stops[0] + 1]
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    correct = numeracy_data.score_completion(text, row["answer"]) if terminated else 0.0
                    results.append(
                        {
                            "id": row["id"],
                            **{key: row[key] for key in ("split", "domain", "task", "difficulty") if key in row},
                            "completion": text,
                            "correct": bool(correct),
                            "finish_reason": "eos" if terminated else "length",
                        }
                    )
    finally:
        tokenizer.padding_side = original_padding
    return results


def training_config(output: Path, epochs: int, seed: int) -> dict:
    if epochs < 5:
        raise ValueError("Budget must allow at least five epochs for two four-point windows")
    return {
        "output_dir": str(output / "checkpoints"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 7,
        "max_grad_norm": 1.0,
        "bf16": True,
        "optim": "adamw_torch",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "completion_only_loss": True,
        "loss_type": "nll",
        "assistant_only_loss": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "packing": False,
        "padding_free": False,
        "max_length": None,
        "use_liger_kernel": False,
        "seed": seed,
        "data_seed": seed,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": EVAL_STEPS,
        "save_total_limit": 2,
        "save_only_model": False,
        "load_best_model_at_end": False,
        "logging_steps": 1,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }


def complete_checkpoint(path: Path) -> bool:
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json")
    return all((path / name).is_file() for name in required) and any(path.glob("adapter_model*.safetensors"))


def resolve_resume(output: Path, requested: str | None) -> Path | None:
    if requested is None:
        return None
    if requested != "auto":
        path = Path(requested)
        if not complete_checkpoint(path):
            raise ValueError(f"Checkpoint lacks optimizer, scheduler, RNG, state, or adapters: {path}")
        return path
    candidates = [path for path in (output / "checkpoints").glob("checkpoint-*") if complete_checkpoint(path)]
    return max(candidates, key=lambda path: int(path.name.split("-")[-1])) if candidates else None


def export_adapter(source: Path, destination: Path, metadata: dict) -> None:
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "adapter"
        staged.mkdir()
        for path in source.iterdir():
            if path.is_file() and (
                path.name.startswith(("adapter_", "tokenizer", "chat_template"))
                or path.name in {"special_tokens_map.json", "README.md"}
            ):
                shutil.copyfile(path, staged / path.name)
        if not (staged / "adapter_config.json").is_file() or not any(staged.glob("adapter_model*.safetensors")):
            raise ValueError("Selected checkpoint lacks a complete PEFT adapter")
        metadata = {**metadata, "files": {path.name: sha256_file(path) for path in staged.glob("adapter_*")}}
        write_json(staged / "numeracy_provenance.json", metadata)
        if destination.exists():
            previous = json.loads((destination / "numeracy_provenance.json").read_text())
            if previous["global_step"] == metadata["global_step"] and previous["files"] == metadata["files"]:
                return
            archive = destination.parent / f"adapter_step_{previous['global_step']}"
            if archive.exists():
                raise FileExistsError(archive)
            destination.replace(archive)
        staged.replace(destination)


class CompletedResume(Exception):
    """The restored checkpoint already met the stopping rule; finalize without an update."""


class ConvergenceMonitor(TrainerCallback):
    def __init__(
        self,
        output: Path,
        tokenizer,
        probe_encoded: list[dict],
        validation_encoded: list[dict],
        validation_rows: list[dict],
        model_name: str,
        revision: str,
    ):
        self.output = output
        self.tokenizer = tokenizer
        self.probe = probe_encoded
        self.validation = validation_encoded
        self.validation_rows = validation_rows
        self.model_name = model_name
        self.revision = revision
        self.collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
        self.history = []
        self.pending = None
        self.best_step = 0
        self.best_loss = math.inf
        self.best_path = output / "initial_adapter"
        self.started = time.monotonic()
        self.elapsed_offset = 0.0
        self.trainer = None

    def write_state(self, status: str, state, stop_reason=None, error=None):
        write_json(
            self.output / "run_state.json",
            {
                "status": status,
                "model": self.model_name,
                "revision": self.revision,
                "last_step": state.global_step,
                "last_epoch": state.epoch,
                "last_monitoring_record": self.history[-1] if self.history else None,
                "selected_best_step": self.best_step,
                "best_checkpoint_path": str(self.best_path),
                "stop_reason": stop_reason,
                "error": error,
                "updated_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            },
        )

    def evaluate(self, state, model, optimizer) -> dict:
        probe_loss, probe_tokens = token_weighted_loss(model, self.probe, self.collator)
        validation_loss, validation_tokens = token_weighted_loss(model, self.validation, self.collator)
        answers = greedy_answers(model, self.tokenizer, self.validation_rows)
        correct = sum(row["correct"] for row in answers)
        write_json(
            self.output / f"validation_step_{state.global_step}.json", {"step": state.global_step, "rows": answers}
        )
        record = {
            "step": state.global_step,
            "epoch": float(state.global_step / EVAL_STEPS),
            "elapsed_seconds": self.elapsed_offset + time.monotonic() - self.started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_probe_loss": probe_loss,
            "train_probe_target_tokens": probe_tokens,
            "validation_loss": validation_loss,
            "validation_target_tokens": validation_tokens,
            "validation_accuracy": correct / len(answers),
            "validation_correct": correct,
            "validation_count": len(answers),
        }
        if validation_loss < self.best_loss:
            self.best_loss, self.best_step = validation_loss, state.global_step
            self.best_path = (
                self.output / "initial_adapter"
                if state.global_step == 0
                else (Path(self.trainer.args.output_dir) / f"checkpoint-{state.global_step}")
            )
            if state.global_step > 0:
                state.best_metric = validation_loss
                state.best_global_step = state.global_step
                state.best_model_checkpoint = str(self.best_path)
        record["best_step"] = self.best_step
        record.update(convergence_status([*self.history, record]))
        record["stop_reason"] = "training_converged" if record["train_converged"] else None
        return record

    def commit_record(self, record, state):
        self.history.append(record)
        append_json(self.output / "monitoring.jsonl", record)
        self.write_state("running", state, record["stop_reason"])
        print(  # noqa: T201
            "CONVERGENCE_CHECKPOINT " + json.dumps({"step": record["step"], "best_step": self.best_step}), flush=True
        )

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        history_path = self.output / "monitoring.jsonl"
        if state.global_step:
            self.history = read_jsonl(history_path)
            if not self.history or self.history[-1]["step"] > state.global_step:
                raise ValueError("Refusing to combine an older checkpoint with later monitoring records")
            best = min(self.history, key=lambda row: row["validation_loss"])
            self.best_loss, self.best_step = best["validation_loss"], best["step"]
            self.best_path = (
                self.output / "initial_adapter"
                if self.best_step == 0
                else (Path(args.output_dir) / f"checkpoint-{self.best_step}")
            )
            self.elapsed_offset = self.history[-1]["elapsed_seconds"]
            # A process can exit after the native checkpoint closes but before on_save
            # publishes its monitoring row. Re-evaluate that saved policy before advancing.
            if self.history[-1]["step"] < state.global_step:
                self.commit_record(self.evaluate(state, model, optimizer), state)
            self.write_state("running", state)
            if self.history[-1]["train_converged"] or state.global_step >= state.max_steps:
                raise CompletedResume()
        else:
            if history_path.exists():
                raise FileExistsError("Existing monitoring history requires --resume")
            model.save_pretrained(self.best_path)
            self.tokenizer.save_pretrained(self.best_path)
            self.commit_record(self.evaluate(state, model, optimizer), state)

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        if state.global_step % EVAL_STEPS == 0:
            self.pending = self.evaluate(state, model, optimizer)
            control.should_save = True
            if self.pending["train_converged"]:
                control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if self.pending is not None:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if not complete_checkpoint(checkpoint):
                raise RuntimeError("Monitoring point has no complete resumable checkpoint")
            self.commit_record(self.pending, state)
            self.pending = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        append_json(self.output / "step_metrics.jsonl", {"step": state.global_step, **(logs or {})})


def check_model(model: str, revision: str) -> None:
    if MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Model and revision must match one of the two pinned Qwen3 base checkpoints")


def load_model(model: str, revision: str):
    check_model(model, revision)
    configure_float32_matmul_precision()
    result = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    finalize_loaded_model(result)
    return result


def train(args) -> dict:
    check_model(args.model, args.revision)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    resume = resolve_resume(output, args.resume)
    if resume is None and args.max_epochs > 20:
        raise ValueError("A fresh comparison is capped at 20 epochs; extend an existing resumable run explicitly")
    rows = load_training_rows(args.train)
    validation = read_jsonl(args.validation)
    if len(rows) != 1024 or len(validation) != 128 or any(row.get("split") != "validation" for row in validation):
        raise ValueError("Controlled comparison requires exactly 1024 training rows and 128 validation rows")
    if {row["id"] for row in rows} & {row["id"] for row in validation}:
        raise ValueError("Training and validation IDs overlap")
    config = training_config(output, args.max_epochs, args.seed)
    lora = {
        "r": 128,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "revision": args.revision,
    }
    provenance = {
        "model": args.model,
        "revision": args.revision,
        "method": "completion-only supervised fine-tuning",
        "config": config,
        "lora": lora,
        "criterion": CRITERION,
        "probe_seed": args.probe_seed,
        "train_sha256": sha256_file(args.train),
        "validation_sha256": sha256_file(args.validation),
        "source_sha256": sha256_file(Path(__file__)),
        "sft_helpers_sha256": sha256_file(Path(encode_supervised_row.__code__.co_filename)),
        "data_adapter_sha256": sha256_file(Path(numeracy_data.__file__)),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft", "halo")
        },
    }
    config_path = output / "training_config.json"
    if config_path.exists():
        original = json.loads(config_path.read_text())
        comparison = {
            **provenance,
            "config": {**provenance["config"], "num_train_epochs": original["config"]["num_train_epochs"]},
        }
        active_path = output / "active_config.json"
        active = json.loads(active_path.read_text()) if active_path.exists() else original
        previous_budget = active["config"]["num_train_epochs"]
        if resume is None or original != comparison or args.max_epochs < previous_budget:
            raise ValueError(
                "Resume may only increase the epoch budget; code, data, model, seeds, and optimizer must match"
            )
        if args.max_epochs > previous_budget:
            append_json(
                output / "budget_extensions.jsonl",
                {
                    "previous_max_epochs": previous_budget,
                    "max_epochs": args.max_epochs,
                    "resume_checkpoint": str(resume),
                    "updated_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                },
            )
    else:
        write_json(config_path, provenance)
    write_json(output / "active_config.json", provenance)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    probe = fixed_probe(rows, args.probe_seed)
    write_json(
        output / "train_probe.json",
        {"ids": [row["id"] for row in probe], "seed": args.probe_seed, "train_sha256": provenance["train_sha256"]},
    )
    encoded = [encode_supervised_row(row, tokenizer) for row in rows]
    probe_encoded = [encode_supervised_row(row, tokenizer) for row in probe]
    validation_encoded = [encode_supervised_row(row, tokenizer) for row in validation]
    write_json(
        output / "prompt_audit.json",
        {
            "mask": "prompt=-100; gold answer+EOS supervised",
            "max_total_tokens": max(len(row["input_ids"]) for row in encoded),
            "first_example": encoded[0],
            "train_rows": len(rows),
            "validation_rows": len(validation),
        },
    )
    model = load_model(args.model, args.revision)
    monitor = ConvergenceMonitor(
        output, tokenizer, probe_encoded, validation_encoded, validation, args.model, args.revision
    )
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**config),
        train_dataset=Dataset.from_list(encoded),
        processing_class=tokenizer,
        peft_config=LoraConfig(**lora),
        callbacks=[monitor],
    )
    monitor.trainer = trainer
    if resume is None:
        write_json(output / "initial_weights.json", adapter_fingerprint(trainer.model))
    try:
        try:
            result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
            train_metrics = result.metrics
        except CompletedResume:
            train_metrics = {"resumed_terminal_checkpoint_without_update": True}
        last = monitor.history[-1]
        stop_reason = "training_converged" if last["train_converged"] else "max_budget"
        if not last["train_converged"] and trainer.state.global_step != args.max_epochs * EVAL_STEPS:
            raise RuntimeError("Training ended before its convergence criterion or budget")
        trainer.state.save_to_json(str(output / "terminal_trainer_state.json"))
        last_checkpoint = Path(config["output_dir"]) / f"checkpoint-{trainer.state.global_step}"
        before = json.loads((output / "initial_weights.json").read_text())
        after = adapter_fingerprint(trainer.model)
        positive_gradient = any(
            isinstance(row.get("grad_norm"), (int, float)) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0
            for row in trainer.state.log_history
        )
        if not positive_gradient or before["sha256"] == after["sha256"]:
            raise RuntimeError("Flat loss cannot establish convergence without verified nonzero weight updates")
        final = {
            "completed": True,
            "model": args.model,
            "revision": args.revision,
            "stop_reason": stop_reason,
            "train_converged": last["train_converged"],
            "validation_plateau": last["validation_plateau"],
            "overfit_warning": last["overfit_warning"],
            "steps": trainer.state.global_step,
            "completed_epochs": trainer.state.global_step / EVAL_STEPS,
            "selected_best_step": monitor.best_step,
            "best_checkpoint_path": str(monitor.best_path),
            "last_checkpoint_path": str(last_checkpoint),
            "best_validation_loss": monitor.best_loss,
            "last_train_probe_loss": last["train_probe_loss"],
            "train_metrics": train_metrics,
            "initial_weights": before,
            "terminal_weights": after,
            "weights_changed": True,
            "max_epochs": args.max_epochs,
            "elapsed_seconds": last["elapsed_seconds"],
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "criterion": CRITERION,
        }
        export_adapter(
            monitor.best_path,
            output / "adapter",
            {
                "model": args.model,
                "revision": args.revision,
                "global_step": monitor.best_step,
                "method": "supervised fine-tuning",
                "training_config_sha256": sha256_file(config_path),
                "train_sha256": provenance["train_sha256"],
                "validation_sha256": provenance["validation_sha256"],
            },
        )
        write_json(output / "training_result.json", final)
        monitor.write_state("completed", trainer.state, stop_reason)
        return final
    except Exception as error:
        monitor.write_state("failed", trainer.state, error=f"{type(error).__name__}: {error}")
        raise


def evaluate(args) -> dict:
    if args.output.exists():
        raise FileExistsError("Heldout evaluation output already exists")
    rows = read_jsonl(args.dataset)
    if any(row.get("split") not in {"test", "test_longer"} for row in rows):
        raise ValueError("Terminal evaluation accepts only the frozen test partitions")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = load_model(args.model, args.revision)
    adapter_record = None
    if args.adapter:
        adapter_record = json.loads((args.adapter / "numeracy_provenance.json").read_text())
        if (adapter_record["model"], adapter_record["revision"]) != (args.model, args.revision):
            raise ValueError("Selected adapter does not match this pinned base model")
        if any(sha256_file(args.adapter / name) != expected for name, expected in adapter_record["files"].items()):
            raise ValueError("Selected adapter weights do not match their recorded hashes")
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        finalize_loaded_model(model)
    predictions = greedy_answers(model, tokenizer, rows)
    result = {
        "model": args.model,
        "revision": args.revision,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_provenance": adapter_record,
        "dataset_sha256": sha256_file(args.dataset),
        "decoding": "greedy, no thinking, max128tokens",
        "count": len(rows),
        "accuracy": sum(row["correct"] for row in predictions) / len(rows),
        "rows": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    return {key: value for key, value in result.items() if key != "rows"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--model", choices=MODEL_REVISIONS, required=True)
        command.add_argument("--revision", required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "train":
            command.add_argument("--train", type=Path, required=True)
            command.add_argument("--validation", type=Path, required=True)
            command.add_argument("--max-epochs", type=int, default=20)
            command.add_argument("--seed", type=int, default=20261213)
            command.add_argument("--probe-seed", type=int, default=20261214)
            command.add_argument("--resume")
        else:
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    result = train(args) if args.command == "train" else evaluate(args)
    print(json.dumps(result), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
