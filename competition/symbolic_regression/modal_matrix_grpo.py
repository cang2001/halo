"""Run and evaluate a bounded matrix-only GRPO pilot on separate Modal GPU workers."""

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

SOURCE = Path(__file__).parent if modal.is_local() else Path("/root/competition/symbolic_regression")
REPOSITORY = SOURCE.parents[1]
CACHE_ROOT = Path("/model-cache")
SOURCE_NAMES = (
    "__init__.py", "generate_thinking_vllm.py", "equations.py", "matrix_tasks.py", "matrix_reward.py",
    "matrix_rollout.py", "matrix_grpo_runtime.py", "matrix_evaluate.py",
)

if not modal.is_local():
    sys.path.insert(0, "/root")
    from competition.symbolic_regression.generate_thinking_vllm import atomic_json
    from competition.symbolic_regression.matrix_rollout import SymbolicRolloutEngine, verify_policy

    if os.environ["MATRIX_WORKER_KIND"] == "trainer":
        import yaml

        from competition.symbolic_regression import matrix_tasks
        from competition.symbolic_regression.matrix_evaluate import evaluate_rollouts
        from competition.symbolic_regression.matrix_grpo_runtime import read_config, run_training


def build_image(tag: str, kind: str):
    image = (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}")
        .entrypoint([])
        .env({"HF_HOME": "/model-cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
              "TOKENIZERS_PARALLELISM": "false", "MATRIX_WORKER_KIND": kind})
        .add_local_file(Path(__file__), "/root/modal_matrix_grpo.py")
    )
    for name in SOURCE_NAMES:
        image = image.add_local_file(SOURCE / name, f"/root/competition/symbolic_regression/{name}")
    return image.add_local_file(REPOSITORY / "competition/forecast_pilot/domain_formulas.py",
                                "/root/competition/forecast_pilot/domain_formulas.py")


app = modal.App("halo-matrix-symbolic-grpo", include_source=False)
model_cache = modal.Volume.from_name("halo-symbolic-regression-models", create_if_missing=True, version=2)
trainer_image = build_image("hopper-1.3.0", "trainer")
rollout_image = build_image("vllm-0.32.0", "rollout")


def hardware_preflight() -> dict:
    result = {}
    for name, command in {
        "disk": ["df", "-h", str(CACHE_ROOT)],
        "memory": ["free", "-m"],
        "gpu": ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader"],
    }.items():
        result[name] = subprocess.check_output(command, text=True)
        logger.info("%s: %s", name, result[name].strip())
    return result


@app.cls(image=rollout_image, gpu="H200", cpu=16, memory=131072, timeout=3600,
         max_containers=1, scaledown_window=1800, volumes={str(CACHE_ROOT): model_cache})
class RolloutWorker:
    model: str = modal.parameter()
    revision: str = modal.parameter()
    seed: int = modal.parameter()

    @modal.enter()
    def load(self):
        logging.basicConfig(level=logging.INFO)
        self.preflight = hardware_preflight()
        self.engine = SymbolicRolloutEngine(model=self.model, revision=self.revision, seed=self.seed)

    @modal.method()
    def generate(self, request: dict, artifact_path: str) -> dict:
        model_cache.reload()
        destination = Path(artifact_path)
        if not destination.is_relative_to(CACHE_ROOT / "matrix-grpo"):
            raise ValueError("Rollout artifacts must remain in the matrix experiment volume")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        result = self.engine.generate(request)
        result["hardware_preflight"] = self.preflight
        atomic_json(destination, result)
        model_cache.commit()
        logger.info("MATRIX_ROLLOUT_COMPLETE phase=%s samples=%d seconds=%.1f",
                    request["round"], len(result["rows"]), result["seconds"])
        return result


def evaluation_request(config: dict, rows: list[dict], adapter: Path, phase: str, policy_step: int) -> dict:
    return {
        "model": config["model"], "revision": config["revision"], "round": phase, "policy_step": policy_step,
        "adapter_path": str(adapter),
        "adapter_files_sha256": verify_policy(adapter, config["model"], config["revision"]),
        "tasks": [{"id": row["task_id"], "prompt": row["prompt"]} for row in rows],
        "samples": 8, "seed": config["seed"] + 100000, "thinking": True,
        "max_new_tokens": config["max_completion_tokens"], "max_prompt_tokens": config["max_prompt_tokens"],
    }


def collect_artifacts(run: Path) -> dict[str, str]:
    files = {}
    for path in run.rglob("*"):
        relative = path.relative_to(run)
        if (path.is_file() and path.suffix in {".json", ".jsonl", ".txt", ".yaml"}
                and not set(relative.parts) & {"policies", "checkpoints", "adapter", "dataset"}):
            files[str(relative)] = path.read_text()
    return files


@app.function(image=trainer_image, gpu="H200", cpu=16, memory=131072, timeout=10800,
              retries=0, volumes={str(CACHE_ROOT): model_cache})
def train_and_evaluate(payload: dict) -> dict:
    logging.basicConfig(level=logging.INFO)
    run = CACHE_ROOT / "matrix-grpo" / payload["run_id"]
    run.mkdir(parents=True, exist_ok=True)
    if (run / "launch.json").exists():
        raise FileExistsError("Refusing to launch the same experiment twice")
    atomic_json(run / "launch.json", payload)
    atomic_json(run / "preflight.json", hardware_preflight())
    started = time.monotonic()
    returncode = 1
    try:
        if hashlib.sha256((run / "dataset/manifest.json").read_bytes()).hexdigest() != payload["dataset_manifest_sha256"]:
            raise ValueError("Uploaded dataset manifest differs from the frozen local dataset")
        for name, expected in payload["source_sha256"].items():
            path = Path(__file__) if name.endswith("/modal_matrix_grpo.py") else Path("/root") / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Uploaded source differs from its launch manifest: {name}")
        config = yaml.safe_load(payload["config_yaml"])
        config.update(dataset_root=str(run / "dataset"), train_file=str(run / "dataset/train.jsonl"),
                      output_dir=str(run / "training"))
        config_path = run / "training.yaml"
        config_path.write_text(yaml.safe_dump(config))
        config = read_config(config_path)
        rows = matrix_tasks.load_rows(Path(config["dataset_root"]), "pilot_eval")
        if len(rows) != 9 or any(row["task_partition"] == "train" for row in rows):
            raise ValueError("The pilot evaluation must use nine frozen task holdouts")
        worker = RolloutWorker(model=config["model"], revision=config["revision"], seed=config["seed"])

        def generate(request: dict, path: Path) -> dict:
            model_cache.commit()
            response = worker.generate.remote(request, str(path))
            model_cache.reload()
            return response

        before_request = evaluation_request(config, rows, Path(config["initial_adapter"]), "before", 0)
        atomic_json(run / "before-request.json", before_request)
        before = generate(before_request, run / "before-rollouts.json")
        before_summary = evaluate_rollouts(Path(config["dataset_root"]), before, run / "before")
        atomic_json(run / "progress.json", {"phase": "before_evaluation_complete", "summary": before_summary})
        model_cache.commit()

        def training_rollout(request: dict) -> dict:
            return generate(request, run / "rollouts" / f"round-{request['round']:03d}.json")

        trained = run_training(config_path, rollout=training_rollout)
        atomic_json(run / "progress.json", {"phase": "training_complete", "training": trained})
        after_request = evaluation_request(config, rows, Path(trained["adapter_path"]), "after", trained["optimizer_steps"])
        atomic_json(run / "after-request.json", after_request)
        after = generate(after_request, run / "after-rollouts.json")
        after_summary = evaluate_rollouts(Path(config["dataset_root"]), after, run / "after")
        atomic_json(run / "result.json", {"completed": True, "training": trained,
                                         "before": before_summary, "after": after_summary,
                                         "convergence_claim": False})
        returncode = 0
    except Exception:
        error = traceback.format_exc()
        (run / "failure.txt").write_text(error)
        logger.exception("Matrix GRPO pilot failed")
    finally:
        atomic_json(run / "status.json", {"returncode": returncode, "seconds": time.monotonic() - started})
        model_cache.commit()
    return {"returncode": returncode, "run_id": payload["run_id"], "remote_root": str(run),
            "files": collect_artifacts(run)}


@app.function(image=rollout_image, cpu=2, memory=8192, timeout=600, retries=0)
def check_serving_api() -> str:
    code = (
        "import importlib.metadata; "
        "from competition.symbolic_regression.matrix_rollout import MODEL,REVISION; "
        "from competition.symbolic_regression.generate_thinking_vllm import engine_arguments,sampling_arguments; "
        "from vllm import SamplingParams; from vllm.engine.arg_utils import EngineArgs; "
        "from vllm.sampling_params import RequestOutputKind; "
        "assert importlib.metadata.version('vllm')=='0.32.0'; "
        "EngineArgs(**{**engine_arguments(MODEL,REVISION,20261213),'logprobs_mode':'processed_logprobs'}); "
        "SamplingParams(**sampling_arguments(8,20261213,4096,{151645,151643}),"
        "output_kind=RequestOutputKind.FINAL_ONLY,logprobs=0); print('Matrix serving API passed')"
    )
    return subprocess.check_output(["python", "-c", code], cwd="/root", text=True)


@app.local_entrypoint()
def check_engine():
    logging.basicConfig(level=logging.INFO)
    logger.info("%s", check_serving_api.remote().strip())


@app.local_entrypoint()
def main(dataset: str, output: str, config: str = "competition/symbolic_regression/matrix-grpo-qwen3-32b.yaml"):
    logging.basicConfig(level=logging.INFO)
    source, destination = Path(dataset).resolve(), Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    run_id = uuid.uuid4().hex
    remote_dataset = f"/matrix-grpo/{run_id}/dataset"
    source_paths = [*(SOURCE / name for name in SOURCE_NAMES), Path(__file__),
                    REPOSITORY / "competition/forecast_pilot/domain_formulas.py"]
    payload = {
        "run_id": run_id, "config_yaml": Path(config).read_text(), "dataset_source": str(source),
        "dataset_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "source_sha256": {str(path.relative_to(REPOSITORY)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in source_paths},
    }
    (destination / "launch.json").write_text(json.dumps(payload, indent=2) + "\n")
    archive = destination / "source"
    for path in source_paths:
        copied = archive / path.relative_to(REPOSITORY)
        copied.parent.mkdir(parents=True, exist_ok=True)
        copied.write_bytes(path.read_bytes())
    with model_cache.batch_upload() as upload:
        upload.put_directory(source, remote_dataset)
    call = train_and_evaluate.spawn(payload)
    (destination / "function_call.json").write_text(json.dumps({"call_id": call.object_id, "run_id": run_id}) + "\n")
    result = call.get()
    for name, content in result["files"].items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content)
        temporary.replace(path)
    logger.info("%s", json.dumps({key: value for key, value in result.items() if key != "files"}))
    if result["returncode"]:
        raise RuntimeError(f"GRPO pilot failed; read {destination / 'failure.txt'}")
