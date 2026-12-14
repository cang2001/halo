"""Number Cookbook completion-only supervised fine-tuning of Qwen3-14B on Modal.

The objective and LoRA settings follow the pinned upstream benchmark_train.py.
This small one-epoch pilot keeps Qwen's original tokenizer and positional encoding,
using the same chat prompt as evaluation and supervising only the gold answer + EOS.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from competition.symbolic_regression import numeracy_data
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
COOKBOOK_REVISION = "46aefaafb2651d5a14853c2c475f3f390b4be78b"
MAX_PROMPT_TOKENS = 512
MAX_ANSWER_TOKENS = 128
MICROBATCH = 2
ACCUMULATION = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_training_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = set()
    for row in rows:
        if row.get("split") != "train" or row["id"] in ids:
            raise ValueError("Training input contains a heldout row or duplicate ID")
        ids.add(row["id"])
        prompt = row["prompt"]
        if len(prompt) != 2 or prompt[0] != {"role": "system", "content": numeracy_data.SYSTEM}:
            raise ValueError("Training and evaluation must use the same system prompt")
        if prompt[1].get("role") != "user" or not isinstance(prompt[1].get("content"), str):
            raise ValueError("Expected one user task without an assistant answer")
        numeracy_data.parse_number(row["answer"])
    if not rows:
        raise ValueError("Training data is empty")
    return rows


def encode_supervised_row(row: dict, tokenizer) -> dict:
    """Keep the complete evaluation prefix and mask it out of next-token loss."""
    prompt = tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
    if not answer_ids or tokenizer.decode(answer_ids, skip_special_tokens=False) != row["answer"]:
        raise ValueError("The original tokenizer must round-trip the exact gold answer")
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define EOS")
    if len(prompt_ids) > MAX_PROMPT_TOKENS or len(answer_ids) + 1 > MAX_ANSWER_TOKENS:
        raise ValueError("Prompt or answer exceeds the pilot bound; no truncation is allowed")
    targets = [*answer_ids, tokenizer.eos_token_id]
    return {
        "input_ids": [*prompt_ids, *targets],
        "labels": [-100] * len(prompt_ids) + targets,
    }


def config_values(output: Path, rows: int, seed: int, epochs: float = 1.0) -> dict:
    if epochs != 1.0:
        raise ValueError("This pilot is bounded to one full training epoch")
    updates = math.ceil(rows / (MICROBATCH * ACCUMULATION))
    return {
        "output_dir": str(output / "checkpoints"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": MICROBATCH,
        "gradient_accumulation_steps": ACCUMULATION,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(7, max(0, updates - 1)),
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
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }


def adapter_fingerprint(model) -> dict:
    digest = hashlib.sha256()
    squared_norm = 0.0
    count = 0
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        value = parameter.detach().to(device="cpu", dtype=torch.float32).contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
        squared_norm += value.double().square().sum().item()
        count += value.numel()
    return {"sha256": digest.hexdigest(), "l2_norm": math.sqrt(squared_norm), "parameters": count}


class TrainingAudit(TrainerCallback):
    def __init__(self, output: Path):
        self.output = output

    def on_log(self, args, state, control, logs=None, **kwargs):
        with (self.output / "step_metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": state.global_step, **(logs or {})}, allow_nan=False) + "\n")


def run(train: Path, output: Path, epochs: float, seed: int, revision: str) -> dict:
    if revision != MODEL_REVISION:
        raise ValueError("Use the pinned Qwen3-14B revision for the paired experiment")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_config.json").exists():
        raise FileExistsError("Refusing to overwrite an existing training record")
    rows = load_training_rows(train)
    values = config_values(output, len(rows), seed, epochs)
    config = SFTConfig(**values)
    lora = {
        "r": 128,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "revision": revision,
    }
    provenance = {
        "method": "Number Cookbook completion-only supervised fine-tuning",
        "objective": "next-token cross-entropy on the gold numeric answer and EOS only",
        "upstream": f"https://github.com/GraphPKU/number_cookbook/blob/{COOKBOOK_REVISION}/src/text_model/benchmark_train.py",
        "model": MODEL_ID,
        "revision": revision,
        "thinking": False,
        "train_sha256": sha256_file(train),
        "train_rows": len(rows),
        "training_script_sha256": sha256_file(Path(__file__)),
        "data_adapter_sha256": sha256_file(Path(numeracy_data.__file__)),
        "config": values,
        "lora": lora,
        "adaptation": "Pinned Qwen3 chat prompt; effective batch16 instead of64; warmup7 instead of100 for64 pilot updates",
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft", "halo")
        },
    }
    write_json(output / "training_config.json", provenance)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    encoded = [encode_supervised_row(row, tokenizer) for row in rows]
    supervised_counts = [sum(label != -100 for label in row["labels"]) for row in encoded]
    write_json(
        output / "prompt_audit.json",
        {
            "rows": len(encoded),
            "maximum_total_tokens": max(len(row["input_ids"]) for row in encoded),
            "supervised_tokens": sum(supervised_counts),
            "minimum_supervised_tokens": min(supervised_counts),
            "mask": "Every evaluation-prompt token is -100; only answer tokens and EOS are supervised",
            "first_example": {
                "id": rows[0]["id"],
                "input_ids": encoded[0]["input_ids"],
                "labels": encoded[0]["labels"],
            },
        },
    )
    configure_float32_matmul_precision()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    finalize_loaded_model(model)
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(encoded),
        processing_class=tokenizer,
        peft_config=LoraConfig(**lora),
        callbacks=[TrainingAudit(output)],
    )
    before = adapter_fingerprint(trainer.model)
    started = time.monotonic()
    trained = trainer.train()
    after = adapter_fingerprint(trainer.model)
    expected_steps = math.ceil(len(rows) / (MICROBATCH * ACCUMULATION))
    positive_gradient = any(
        isinstance(row.get("grad_norm"), (int, float)) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0
        for row in trainer.state.log_history
    )
    completed = trainer.state.global_step == expected_steps
    changed = positive_gradient and before["sha256"] != after["sha256"]
    result = {
        "method": "supervised fine-tuning",
        "completed": completed,
        "weights_changed": changed,
        "steps": trainer.state.global_step,
        "epochs": trainer.state.epoch,
        "train_rows": len(rows),
        "seconds": time.monotonic() - started,
        "before": before,
        "after": after,
        "train_metrics": trained.metrics,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
    }
    trainer.state.save_to_json(str(output / "trainer_state.json"))
    write_json(output / "training_result.json", result)
    if not completed or not changed:
        raise RuntimeError("SFT did not complete with verified weight updates; adapter not exported")
    adapter = output / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    write_json(
        adapter / "numeracy_provenance.json",
        {
            "method": "supervised fine-tuning",
            "model": MODEL_ID,
            "revision": revision,
            "global_step": trainer.state.global_step,
            "training_config_sha256": sha256_file(output / "training_config.json"),
            "train_sha256": provenance["train_sha256"],
            "before": before,
            "after": after,
            "files": {
                name: sha256_file(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")
            },
        },
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--revision", default=MODEL_REVISION)
    args = parser.parse_args()
    logger.info("%s", json.dumps(run(args.train, args.output, args.epochs, args.seed, args.revision)))


if __name__ == "__main__":
    main()
