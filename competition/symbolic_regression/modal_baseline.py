"""Run frozen Qwen prompts on one Modal GPU using a persistent model cache."""

import hashlib
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-14B"
MODEL_REVISIONS = {
    MODEL: "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}


def validate_request_model(requests: str, model: str, revision: str, samples: int) -> None:
    if MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Use the pinned revision for the selected Qwen3 model")
    payload = json.loads(requests)
    if ("model" in payload and payload["model"] != model) or (
        "revision" in payload and payload["revision"] != revision
    ):
        raise ValueError("Requested model differs from the frozen evaluation requests")
    if "samples_per_task" in payload and payload["samples_per_task"] != samples:
        raise ValueError("Sample count differs from the frozen evaluation requests")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_adapter(adapter: Path, model: str, revision: str) -> dict:
    """Check the selected numeric adapter against its pinned base and recorded weights."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    provenance_path = adapter / "numeracy_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if config.get("base_model_name_or_path") != model or config.get("revision") not in (None, revision):
        raise ValueError("Adapter configuration does not match the pinned evaluation base")
    if (provenance.get("model"), provenance.get("revision")) != (model, revision):
        raise ValueError("Numeric adapter provenance does not match the pinned evaluation base")
    expected = provenance.get("files", {})
    weights = {path.name for path in adapter.glob("adapter_model*.safetensors")}
    if not weights or not {"adapter_config.json", *weights} <= expected.keys():
        raise ValueError("Numeric adapter provenance does not cover its configuration and weights")
    for name, digest in expected.items():
        if Path(name).name != name or file_sha256(adapter / name) != digest:
            raise ValueError(f"Numeric adapter file hash mismatch: {name}")
    return {"record": provenance, "record_sha256": file_sha256(provenance_path)}


def attach_verified_adapter(result_path: Path, verified: dict) -> None:
    result = json.loads(result_path.read_text())
    adapter = result["adapter"]
    hashes = adapter["files_sha256"]
    if hashes.get("numeracy_provenance.json") != verified["record_sha256"] or any(
        hashes.get(name) != digest for name, digest in verified["record"]["files"].items()
    ):
        raise ValueError("Adapter files changed between verification and generation")
    adapter["verified_numeracy_provenance"] = verified
    result_path.write_text(json.dumps(result, indent=2) + "\n")


def generation_command(
    request_path: Path, result_path: Path, revision: str, samples: int, seed: int, options: dict
) -> list[str]:
    allowed = {
        "model",
        "adapter",
        "batch-size",
        "max-new-tokens",
        "greedy",
        "thinking",
        "temperature",
        "top-p",
        "top-k",
    }
    if options.keys() - allowed:
        raise ValueError("Generation options cannot override the frozen revision, sample count, or seed")
    command = [
        "python",
        "/root/generate.py",
        "--requests",
        str(request_path),
        "--output",
        str(result_path),
        "--revision",
        revision,
        "--samples",
        str(samples),
        "--seed",
        str(seed),
    ]
    for key, value in options.items():
        if isinstance(value, bool):
            if value:
                command.append(f"--{key}")
        elif value is not None and value != "":
            command.extend((f"--{key}", str(value)))
    return command


app = modal.App("halo-symbolic-regression-baseline", include_source=False)
model_cache = modal.Volume.from_name("halo-symbolic-regression-models", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/model-cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__).with_name("generate.py"), "/root/generate.py")
    .add_local_file(Path(__file__).with_name("generate_thinking_vllm.py"), "/root/generate_thinking_vllm.py")
    .add_local_file(Path(__file__), "/root/modal_baseline.py")
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    .env({"HF_HOME": "/model-cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__).with_name("generate_thinking_vllm.py"), "/root/generate.py")
    .add_local_file(Path(__file__).with_name("generate_thinking_vllm.py"), "/root/generate_thinking_vllm.py")
    .add_local_file(Path(__file__), "/root/modal_baseline.py")
)


def run_generation(requests: str, revision: str, samples: int, seed: int, run_id: str, options: dict) -> dict:
    logging.basicConfig(level=logging.INFO)
    model = options.get("model", MODEL)
    validate_request_model(requests, model, revision, samples)
    preflight = {}
    for name, command in {
        "disk": ["df", "-h", "/model-cache"],
        "memory": ["free", "-m"],
        "gpu": ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader"],
    }.items():
        preflight[name] = subprocess.check_output(command, text=True)
        logger.info("%s: %s", name, preflight[name].strip())
    verified_adapter = verify_adapter(Path(options["adapter"]), model, revision) if options.get("adapter") else None
    run = Path("/model-cache/baseline") / run_id
    run.mkdir(parents=True)
    request_path = run / "requests.json"
    request_path.write_text(requests)
    (run / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    result_path = run / "generations.json"
    command = generation_command(request_path, result_path, revision, samples, seed, options)
    started = time.monotonic()
    log_path = run / "run.log"
    with (
        log_path.open("w") as log,
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy(), text=True
        ) as process,
    ):
        for line in process.stdout:
            log.write(line)
            log.flush()
            logger.info("%s", line.rstrip())
            if line.startswith("THINKING_PROGRESS "):
                model_cache.commit()
        returncode = process.wait()
    if returncode == 0 and verified_adapter is not None:
        attach_verified_adapter(result_path, verified_adapter)
    model_cache.commit()
    files = {path.name: path.read_text() for path in run.iterdir() if path.suffix in {".json", ".log"}}
    return {"returncode": returncode, "seconds": time.monotonic() - started, "run_id": run_id, "files": files}


sample = app.function(
    name="sample",
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=1800,
    retries=0,
    volumes={"/model-cache": model_cache},
)(run_generation)
sample_vllm = app.function(
    name="sample_vllm",
    image=vllm_image,
    gpu="H200",
    cpu=16,
    memory=131072,
    timeout=3600,
    retries=0,
    volumes={"/model-cache": model_cache},
)(run_generation)


@app.function(image=vllm_image, cpu=2, memory=8192, timeout=600, retries=0)
def check_vllm_image() -> str:
    code = (
        "import importlib.metadata; import generate; "
        "from vllm import SamplingParams; from vllm.engine.arg_utils import EngineArgs; "
        "from vllm.lora.request import LoRARequest; from vllm.sampling_params import RequestOutputKind; "
        "version=importlib.metadata.version('vllm'); assert version=='0.32.0',version; "
        "model='Qwen/Qwen3-14B'; "
        "EngineArgs(**generate.engine_arguments(model,generate.MODEL_REVISIONS[model],20261212)); "
        "SamplingParams(**generate.sampling_arguments(8,20261212,8192,{151645,151643}),"
        "output_kind=RequestOutputKind.FINAL_ONLY); "
        "LoRARequest('selected-numeracy',1,'/model-cache/adapter'); "
        "print('vLLM API preflight passed:',version)"
    )
    return subprocess.check_output(["python", "-c", code], text=True)


@app.local_entrypoint()
def check_engine():
    logging.basicConfig(level=logging.INFO)
    logger.info("%s", check_vllm_image.remote())


@app.local_entrypoint()
def main(
    requests: str,
    output: str,
    revision: str,
    samples: int = 8,
    seed: int = 20261211,
    adapter: str = "",
    batch_size: int = 1,
    max_new_tokens: int = 256,
    greedy: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    model: str = MODEL,
    thinking: bool = False,
    gpu: str = "H100",
    timeout_seconds: int = 1800,
    engine: str = "hf",
):
    request_text = Path(requests).read_text()
    validate_request_model(request_text, model, revision, samples)
    if gpu not in {"H100", "H200"} or timeout_seconds <= 0:
        raise ValueError("Choose H100 or H200 and a positive function timeout")
    if engine not in {"hf", "vllm"} or (engine == "vllm" and not thinking):
        raise ValueError("Choose hf or the thinking-enabled vllm engine")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    run_id = uuid.uuid4().hex
    options = {
        "model": model,
        "adapter": adapter,
        "batch-size": batch_size,
        "max-new-tokens": max_new_tokens,
        "greedy": greedy,
        "temperature": temperature,
        "top-p": top_p,
        "top-k": top_k,
    }
    if thinking:
        options["thinking"] = True
    (destination / "launch.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model": model,
                "revision": revision,
                "samples": samples,
                "seed": seed,
                "volume": "halo-symbolic-regression-models",
                "remote_output": f"/baseline/{run_id}",
                "image": (
                    "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
                    if engine == "vllm"
                    else "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
                ),
                "engine": engine,
                "gpu": gpu,
                "timeout_seconds": timeout_seconds,
                "generation_options": options,
            },
            indent=2,
        )
        + "\n"
    )
    worker = sample_vllm if engine == "vllm" else sample
    worker = worker.with_options(gpu=gpu, timeout=timeout_seconds)
    call = worker.spawn(request_text, revision, samples, seed, run_id, options)
    (destination / "function_call.json").write_text(json.dumps({"function_call_id": call.object_id}) + "\n")
    result = call.get()
    for name, contents in result.pop("files").items():
        target = destination / name
        temporary = target.with_suffix(target.suffix + ".launcher.tmp")
        temporary.write_text(contents)
        temporary.replace(target)
    status = destination / "status.json"
    temporary = status.with_suffix(".launcher.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(status)
    if result["returncode"] != 0:
        raise RuntimeError(f"Baseline failed; inspect {destination / 'run.log'}")
