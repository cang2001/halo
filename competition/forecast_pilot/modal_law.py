"""Sample Qwen feature sets and run the Halo LoRA SFT job for the law-training quick test on one Modal H100."""

import io
import json
import logging
import subprocess
import tarfile
import time
from pathlib import Path

import modal

if not modal.is_local():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Each model's recipe and chat-template switches. Qwen3-8B is a hybrid thinking model with no instruct-only
# release; thinking is turned off so it answers directly, as the 4B instruct model does, in sampling and in training.
MODELS = {
    "Qwen/Qwen3-4B-Instruct-2507": {"recipe": "competition/forecast_pilot/law-sft-qwen3-4b-lora.yaml", "template": {}},
    "Qwen/Qwen3-8B": {
        "recipe": "competition/forecast_pilot/law-sft-qwen3-8b-lora.yaml",
        "template": {"enable_thinking": False},
    },
    "Qwen/Qwen3-14B": {
        "recipe": "competition/forecast_pilot/law-sft-qwen3-14b-lora.yaml",
        "grpo_recipe": "competition/forecast_pilot/law-grpo-qwen3-14b-lora.yaml",
        "grpo_kl_recipe": "competition/forecast_pilot/law-grpo-kl-qwen3-14b-lora.yaml",
        "template": {"enable_thinking": False},
    },
}
GPU = "H100"
TIMEOUT_SECONDS = 50 * 60
# Qwen's recommended sampling for the 2507 instruct model; every arm shares it.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 192}
BATCH_PROMPTS = 32
# Opening every reply with this forces a JSON array of strings, so base and tuned replies share one format.
PREFILL = '["'
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/repo")

app = modal.App("halo-law-training")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .add_local_file(REPO / "scripts/training/sft.py", "/root/repo/scripts/training/sft.py")
    .add_local_file(REPO / "scripts/training/grpo/offline.py", "/root/repo/scripts/training/grpo/offline.py")
)
for spec in MODELS.values():
    for key in ("recipe", "grpo_recipe", "grpo_kl_recipe"):
        if key in spec:
            image = image.add_local_file(REPO / spec[key], f"/root/repo/{spec[key]}")
# Each training method's script, the model entry holding its recipe, and the folder its recipe reads rows from.
METHODS = {
    "sft": ("scripts/training/sft.py", "recipe", "data/law-sft"),
    "grpo": ("scripts/training/grpo/offline.py", "grpo_recipe", "data/law-grpo"),
    "grpo-kl": ("scripts/training/grpo/offline.py", "grpo_kl_recipe", "data/law-grpo"),
}
ENV = {"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}


def _load(model_id: str, adapter_dir: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
    return tokenizer, model.eval()


def _sample(
    tokenizer,
    model,
    requests: list[dict],
    samples: int,
    seed: int,
    template: dict,
    prefix: str = "",
    batch_prompts: int = BATCH_PROMPTS,
) -> list[dict]:
    """Draw ``samples`` replies per request in prompt batches; batch b uses seed ``seed + b``.

    A ``prefix`` is appended after the generation prompt and kept at the start of each completion.
    """
    rows = []
    for b in range(0, len(requests), batch_prompts):
        batch = requests[b : b + batch_prompts]
        texts = [
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, **template)
            + prefix
            for r in batch
        ]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(seed + b)
        with torch.no_grad():
            output = model.generate(
                **encoded,
                do_sample=True,
                num_return_sequences=samples,
                pad_token_id=tokenizer.pad_token_id,
                **SAMPLING,
            )
        new = output[:, encoded["input_ids"].shape[1] :]
        for j, ids in enumerate(new):
            request = batch[j // samples]
            completion = prefix + tokenizer.decode(ids, skip_special_tokens=True)
            rows.append({"id": request["id"], "sample": j % samples, "completion": completion})
        logger.info("sampled %d of %d prompts", b + len(batch), len(requests))
    return rows


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_SECONDS, env=ENV, retries=0, single_use_containers=True)
def sample_base(payload: dict) -> dict:
    """Sample the base model for every request group in ``payload`` and return rows per group."""
    started = time.time()
    spec = MODELS[payload["model"]]
    tokenizer, model = _load(payload["model"], None)
    out = {
        group: _sample(
            tokenizer,
            model,
            reqs,
            payload["samples"],
            payload["seed"],
            spec["template"],
            batch_prompts=payload["batch"],
        )
        for group, reqs in payload["groups"].items()
    }
    return {"rows": out, "seconds": time.time() - started, "gpu": torch.cuda.get_device_name(0)}


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_SECONDS, env=ENV, retries=0, single_use_containers=True)
def train_and_sample(payload: dict) -> dict:
    """Run Halo's SFT or offline-GRPO script on the rows, then sample the tuned adapter on the eval requests."""
    started = time.time()
    work = Path("/root/repo")
    script, recipe_key, data_dir = METHODS[payload.get("method", "sft")]
    data = work / data_dir
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.jsonl").write_text(payload["train_jsonl"])
    spec = MODELS[payload["model"]]
    command = [
        "python",
        script,
        spec[recipe_key],
        "--report_to=none",
        f"--seed={payload['train_seed']}",
        "--output_dir=checkpoints/law-sft",
    ]
    done = subprocess.run(command, cwd=work, capture_output=True, text=True, check=False)
    log = done.stdout[-20000:] + "\n--- stderr ---\n" + done.stderr[-20000:]
    if done.returncode != 0:
        return {"status": "failed", "log": log, "seconds": time.time() - started}
    checkpoints = sorted((work / "checkpoints/law-sft").glob("checkpoint-*"))
    adapter = str(checkpoints[-1])
    tokenizer, model = _load(payload["model"], adapter)
    rows = _sample(
        tokenizer,
        model,
        payload["eval"],
        payload["samples"],
        payload["seed"],
        spec["template"],
        batch_prompts=payload["batch"],
    )
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add(adapter, arcname="adapter")
    return {
        "status": "complete",
        "rows": rows,
        "adapter_tar": archive.getvalue(),
        "log": log,
        "seconds": time.time() - started,
        "gpu": torch.cuda.get_device_name(0),
    }


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_SECONDS, env=ENV, retries=0, single_use_containers=True)
def sample_variants(payload: dict) -> dict:
    """Sample the base model and each given adapter on the eval requests with the same prefix and seed."""
    started = time.time()
    spec = MODELS[payload["model"]]
    out = {}
    for label, adapter_tar in payload["variants"].items():
        adapter = None
        if adapter_tar is not None:
            adapter = f"/tmp/adapters/{label}"
            with tarfile.open(fileobj=io.BytesIO(adapter_tar), mode="r:gz") as tar:
                tar.extractall(adapter, filter="data")
            adapter += "/adapter"
        tokenizer, model = _load(payload["model"], adapter)
        out[label] = _sample(
            tokenizer,
            model,
            payload["eval"],
            payload["samples"],
            payload["seed"],
            spec["template"],
            payload["prefix"],
            payload["batch"],
        )
        del model
        torch.cuda.empty_cache()
    return {"rows": out, "seconds": time.time() - started, "gpu": torch.cuda.get_device_name(0)}


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


@app.local_entrypoint()
def main(
    stage: str,
    directory: str,
    seed: int = 7,
    train_seed: int = 0,
    sft: str = "sft",
    label: str = "tuned",
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    variants: str = "",
    method: str = "sft",
    batch: int = BATCH_PROMPTS,
):
    """Run a stage: ``base`` samples base Qwen on train and eval prompts, ``tune`` trains then samples the adapter,
    ``prefill`` and ``sample`` sample base and saved adapters on the eval prompts with and without the forced start."""
    if model not in MODELS:
        raise ValueError(f"No recipe for {model!r}; known: {sorted(MODELS)}")
    out = Path(directory)
    requests = json.loads((out / "requests.json").read_text())
    if stage == "base":
        payload = {"groups": {"train": requests["train"], "eval": requests["eval"] + requests["real"]}}
        payload.update(model=model, samples=requests["samples"], seed=seed, batch=batch)
        result = sample_base.remote(payload)
        meta = {
            "model": model,
            "template": MODELS[model]["template"],
            "sampling": SAMPLING,
            "seed": seed,
            "batch_prompts": batch,
            "seconds": result["seconds"],
            "gpu": result["gpu"],
        }
        _write(out / "qwen-train.json", {**meta, "rows": result["rows"]["train"]})
        _write(out / "eval-base.json", {**meta, "rows": result["rows"]["eval"]})
    elif stage == "tune":
        payload = {
            "train_jsonl": (out / sft / "train.jsonl").read_text(),
            "eval": requests["eval"] + requests["real"],
            "samples": requests["samples"],
            "seed": seed,
            "train_seed": train_seed,
            "model": model,
            "method": method,
            "batch": batch,
        }
        result = train_and_sample.remote(payload)
        (out / f"train-{label}-{train_seed}.log").write_text(result["log"])
        if result["status"] != "complete":
            raise RuntimeError(f"Training failed; see train-{label}-{train_seed}.log")
        (out / f"adapter-{label}-{train_seed}.tar.gz").write_bytes(result["adapter_tar"])
        meta = {
            "model": model,
            "template": MODELS[model]["template"],
            "sampling": SAMPLING,
            "seed": seed,
            "train_seed": train_seed,
            "batch_prompts": batch,
            "seconds": result["seconds"],
        }
        _write(
            out / f"eval-{label}.json",
            {**meta, "sft": sft, "method": method, "gpu": result["gpu"], "rows": result["rows"]},
        )
    elif stage in ("prefill", "sample"):
        labels = [x for x in variants.split(",") if x]
        prefix = PREFILL if stage == "prefill" else ""
        payload = {
            "model": model,
            "eval": requests["eval"] + requests["real"],
            "samples": requests["samples"],
            "seed": seed,
            "prefix": prefix,
            "batch": batch,
            "variants": {
                label: None if label == "base" else (out / f"adapter-{label}-{train_seed}.tar.gz").read_bytes()
                for label in labels
            },
        }
        result = sample_variants.remote(payload)
        for label, rows in result["rows"].items():
            meta = {"model": model, "template": MODELS[model]["template"], "sampling": SAMPLING, "seed": seed}
            meta.update(prefix=prefix, batch_prompts=batch, seconds=result["seconds"], gpu=result["gpu"])
            suffix = "-prefill" if stage == "prefill" else ""
            _write(out / f"eval-{label}{suffix}.json", {**meta, "rows": rows})
    else:
        raise ValueError(f"Unknown stage {stage!r}")
