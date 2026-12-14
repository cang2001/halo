"""Queue a budget-bounded symbolic-regression experiment on Modal."""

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
    "__init__.py",
    "generate_thinking_vllm.py",
    "equations.py",
    "matrix_tasks.py",
    "matrix_reward.py",
    "matrix_rollout.py",
    "matrix_grpo_runtime.py",
    "matrix_evaluate.py",
    "matrix_factorial_budget.py",
    "matrix_factorial_protocol.py",
    "matrix_factorial_evaluate.py",
    "matrix_factorial_runtime.py",
    "matrix_factorial_rollout.py",
    "matrix_factorial_state.py",
)

sys.path.insert(0, str(REPOSITORY))
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS  # noqa: E402
from competition.symbolic_regression.matrix_factorial_budget import budget_contract, equal_arm_seconds  # noqa: E402

if not modal.is_local():
    import yaml

    from competition.symbolic_regression.generate_thinking_vllm import atomic_json
    from competition.symbolic_regression.matrix_factorial_rollout import FactorialRolloutEngine
    from competition.symbolic_regression.matrix_factorial_state import (
        payload_sha256,
        publish_evaluation,
        recover_training_arm,
    )
    from competition.symbolic_regression.matrix_rollout import verify_policy

    if os.environ["MATRIX_WORKER_KIND"] == "trainer":
        from competition.symbolic_regression.matrix_factorial_runtime import run_training
    elif os.environ["MATRIX_WORKER_KIND"] == "driver":
        from competition.symbolic_regression.matrix_factorial_evaluate import evaluate_rollouts
        from competition.symbolic_regression.matrix_factorial_protocol import (
            load_protocol,
            load_protocol_rows,
            selected_cells,
        )
        from competition.symbolic_regression.matrix_factorial_state import ExperimentState


def build_image(tag: str, role: str):
    image = (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}")
        .entrypoint([])
        .env(
            {
                "HF_HOME": "/model-cache/hf",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "MATRIX_WORKER_KIND": role,
            }
        )
        .add_local_file(Path(__file__), "/root/modal_matrix_factorial.py")
    )
    for name in SOURCE_NAMES:
        image = image.add_local_file(SOURCE / name, f"/root/competition/symbolic_regression/{name}")
    return image.add_local_file(
        REPOSITORY / "competition/forecast_pilot/domain_formulas.py",
        "/root/competition/forecast_pilot/domain_formulas.py",
    )


app = modal.App("halo-matrix-factorial-grpo", include_source=False)
model_cache = modal.Volume.from_name("halo-symbolic-regression-models", create_if_missing=True, version=2)
trainer_image = build_image("hopper-1.3.0", "trainer")
driver_image = build_image("hopper-1.3.0", "driver")
rollout_image = build_image("vllm-0.32.0", "rollout")


def preflight_hardware() -> dict:
    result = {}
    for name, command in {
        "disk": ["df", "-h", str(CACHE_ROOT)],
        "memory": ["free", "-m"],
        "gpu": ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader"],
    }.items():
        result[name] = subprocess.check_output(command, text=True)
        logger.info("%s: %s", name, result[name].strip())
    return result


@app.cls(
    image=rollout_image,
    gpu="H200",
    cpu=(16.0, 16.0),
    memory=(131072, 131072),
    timeout=7200,
    startup_timeout=1200,
    max_containers=1,
    scaledown_window=1800,
    volumes={str(CACHE_ROOT): model_cache},
)
class FactorialSampler:
    run_id: str = modal.parameter()
    model: str = modal.parameter()
    revision: str = modal.parameter()
    seed: int = modal.parameter()

    @modal.enter()
    def load(self):
        logging.basicConfig(level=logging.INFO)
        self.hardware = preflight_hardware()
        self.engine = FactorialRolloutEngine(model=self.model, revision=self.revision, seed=self.seed)

    @modal.method()
    def generate(self, request: dict, artifact_path: str) -> dict:
        model_cache.reload()
        path = Path(artifact_path)
        root = CACHE_ROOT / "matrix-factorial" / self.run_id
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Rollout output must belong to this experiment")
        request_digest = payload_sha256(request)
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("request_sha256") != request_digest:
                raise ValueError("Existing rollout belongs to a different request")
            return cached
        path.parent.mkdir(parents=True, exist_ok=True)
        response = self.engine.generate(request)
        response["request_sha256"] = request_digest
        response["hardware_preflight"] = self.hardware
        atomic_json(path, response)
        model_cache.commit()
        logger.info(
            "FACTORIAL_GENERATION phase=%s completions=%d seconds=%.1f",
            request["round"],
            len(response["rows"]),
            response["seconds"],
        )
        return response


def remote_rollout(worker, request: dict, path: Path) -> dict:
    model_cache.commit()
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("request_sha256") != payload_sha256(request):
            raise ValueError("Existing rollout belongs to a different request")
        return cached
    response = worker.generate.remote(request, str(path))
    model_cache.reload()
    return response


@app.function(
    image=trainer_image,
    gpu="H200",
    cpu=(16.0, 16.0),
    memory=(131072, 131072),
    timeout=43200,
    startup_timeout=1200,
    max_containers=1,
    single_use_containers=True,
    retries=0,
    volumes={str(CACHE_ROOT): model_cache},
)
def train_arm(run_id: str, config: dict) -> dict:
    logging.basicConfig(level=logging.INFO)
    model_cache.reload()
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    recovered = recover_training_arm(root, config)
    if recovered is not None:
        if recovered["completed"]:
            adapter = Path(recovered["best_adapter_path"])
            if adapter.resolve() != (root / "best_adapter").resolve():
                raise ValueError("Saved training result selects an adapter outside its own arm")
            verify_policy(adapter, config["model"], config["revision"])
        return recovered
    atomic_json(root / "preflight.json", preflight_hardware())
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    worker = FactorialSampler(run_id=run_id, model=config["model"], revision=config["revision"], seed=config["seed"])
    calls = 0

    def rollout(request: dict) -> dict:
        nonlocal calls
        destination = root / "remote-rollouts" / f"call-{calls:05d}.json"
        calls += 1
        return remote_rollout(worker, request, destination)

    try:
        result = run_training(path, rollout=rollout)
    except Exception:
        error = traceback.format_exc()
        (root / "failure.txt").write_text(error)
        logger.exception("Factorial training arm failed: %s", config["cell"])
        result = {"completed": False, "cell": config["cell"], "stop_reason": "exception", "error": error}
        atomic_json(root / "arm_failure.json", result)
    except BaseException:
        try:
            model_cache.commit()
        except BaseException:
            logger.exception("Could not persist interrupted training state")
        raise
    model_cache.commit()
    return result


def set_phase(root: Path, phase: str, **details) -> None:
    record = {"phase": phase, "timestamp_unix": time.time(), **details}
    atomic_json(root / "progress.json", record)
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    model_cache.commit()
    logger.info("FACTORIAL_PHASE %s", phase)


def build_request(config: dict, rows: list[dict], adapter: str | None, stage: str, cell: str, step: int) -> dict:
    seed_offset = {"preflight": 200000, "final": 100000}[stage]
    return {
        "model": config["model"],
        "revision": config["revision"],
        "round": f"{stage}-{cell}",
        "policy_step": step,
        "adapter_path": adapter,
        "adapter_files_sha256": verify_policy(Path(adapter), config["model"], config["revision"]) if adapter else {},
        "tasks": [{"id": row["task_id"], "prompt": row["prompt"]} for row in rows],
        "samples": 8,
        "seed": config["seed"] + seed_offset,
        "thinking": True,
        "max_new_tokens": config["max_completion_tokens"],
        "max_prompt_tokens": config["max_prompt_tokens"],
    }


def collect_small_artifacts(root: Path) -> dict:
    result = {}
    excluded = {
        "dataset",
        "protocol",
        "policies",
        "checkpoints",
        "adapter",
        "best_adapter",
        "last_adapter",
        "remote-rollouts",
        "source",
        ".scoring",
    }
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if (
            not path.is_file()
            or set(relative.parts) & excluded
            or path.suffix not in {".json", ".jsonl", ".yaml", ".txt"}
            or "rollout" in path.name
            or "request" in path.name
        ):
            continue
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError(f"Unexpectedly large report artifact: {relative}")
        result[str(relative)] = path.read_text()
    return result


def arm_config(config: dict, root: Path, cell: str, max_runtime_seconds: int) -> dict:
    keys = (
        "model",
        "revision",
        "seed",
        "max_steps",
        "max_prompt_tokens",
        "max_completion_tokens",
        "learning_rate",
        "validation_interval",
        "early_stopping_patience",
        "min_steps",
        "export_reserve_seconds",
    )
    return {
        **{key: config[key] for key in keys},
        "cell": cell,
        "initial_adapter": config["numeracy_adapter"] if cell == "sft_grpo" else None,
        "dataset_root": str(root / "dataset"),
        "protocol_root": str(root / "protocol"),
        "train_file": str(root / "protocol/train.jsonl"),
        "output_dir": str(root / "training" / cell),
        "max_runtime_seconds": max_runtime_seconds,
        "resume_from_checkpoint": None,
    }


@app.function(
    image=driver_image,
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    timeout=86400,
    max_containers=1,
    retries=0,
    volumes={str(CACHE_ROOT): model_cache},
)
def run_experiment(payload: dict) -> dict:
    logging.basicConfig(level=logging.INFO)
    model_cache.reload()
    root = CACHE_ROOT / "matrix-factorial" / payload["run_id"]
    state = ExperimentState(root, payload, model_cache.commit)
    terminal = state.terminal_returncode()
    if terminal is not None:
        return {
            "returncode": terminal, "run_id": payload["run_id"], "remote_root": str(root),
            "files": collect_small_artifacts(root),
        }
    result = state.result
    returncode = 1
    try:
        for name, digest in payload["source_sha256"].items():
            source = Path(__file__) if name.endswith("/modal_matrix_factorial.py") else Path("/root") / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Uploaded source differs from its frozen manifest: {name}")
        for directory, key in (("dataset", "dataset_manifest_sha256"), ("protocol", "protocol_manifest_sha256")):
            if hashlib.sha256((root / directory / "manifest.json").read_bytes()).hexdigest() != payload[key]:
                raise ValueError(f"Uploaded {directory} differs from the launch manifest")
        config = yaml.safe_load(payload["config_yaml"])
        (root / "config.yaml").write_text(payload["config_yaml"])
        protocol = load_protocol(root / "dataset", root / "protocol")
        if (config["model"], config["revision"]) != (protocol["model"], protocol["revision"]):
            raise ValueError("Configuration and frozen protocol have different base models")
        training_cells = tuple(config.get("training_cells", ("grpo_only", "sft_grpo")))
        expected_cells = selected_cells(training_cells)
        if protocol["cells"] != expected_cells:
            raise ValueError("Configuration and frozen protocol select different training cells")
        result.update(expected_cells=list(expected_cells), model=config["model"], revision=config["revision"])
        for left, right in (
            ("seed", "seed"),
            ("max_completion_tokens", "max_new_tokens"),
            ("max_prompt_tokens", "max_prompt_tokens"),
        ):
            if config[left] != protocol["protocol"][right]:
                raise ValueError(f"Configuration and frozen sampling protocol disagree: {left}")
        worker = FactorialSampler(
            run_id=payload["run_id"], model=config["model"], revision=config["revision"], seed=config["seed"]
        )
        speeds = []

        def evaluate(stage: str, cell: str, adapter: str | None, step: int = 0) -> dict:
            rows = load_protocol_rows(root / "dataset", root / "protocol", stage=stage)
            request = build_request(config, rows, adapter, stage, cell, step)

            def compute(directory: Path) -> tuple[dict, float]:
                set_phase(root, f"{stage}_{cell}")
                response = remote_rollout(worker, request, directory / "rollouts.json")
                tokens = sum(row["completion_tokens"] for row in response["rows"])
                summary = publish_evaluation(
                    directory,
                    lambda output: evaluate_rollouts(
                        root / "dataset", root / "protocol", response, output, stage=stage, cell=cell
                    ),
                )
                return summary, tokens / max(response["seconds"], 1)

            summary, speed = state.evaluate(stage, cell, request, compute)
            speeds.append(speed)
            return summary

        policies = {"original": None, "cookbook_sft": config["numeracy_adapter"]}
        for cell, adapter in policies.items():
            summary = evaluate("preflight", cell, adapter)
            result["preflight"][cell] = summary
            statistics = summary["all_tasks"]
            diagnostics = summary["group_diagnostics"]
            mixed = round(diagnostics["groups"] * diagnostics["nonzero_variance_group_fraction"])
            if (
                statistics["valid_candidate_fraction"] < config["preflight_min_valid_fraction"]
                or mixed < config["preflight_min_mixed_groups"]
            ):
                raise RuntimeError(f"Preflight has insufficient completed formulas or reward variation for {cell}")
        for cell, adapter in policies.items():
            result["cells"][cell] = evaluate("final", cell, adapter)
            atomic_json(root / "result.json", result)
        allocation = state.allocate(
            lambda: equal_arm_seconds(
                payload["deadline_unix"] - time.time(), 12, config["max_completion_tokens"], min(speeds),
                training_arms=len(training_cells),
            )
        )
        for cell in training_cells:
            configuration = arm_config(config, root, cell, allocation["max_runtime_seconds_per_arm"])
            set_phase(root, f"training_{cell}", max_runtime_seconds=configuration["max_runtime_seconds"])
            training = state.train(
                cell, configuration,
                lambda configuration=configuration: train_arm.spawn(payload["run_id"], configuration),
                modal.FunctionCall.from_id, model_cache.reload,
            )
            result["training"][cell] = training
            atomic_json(root / "result.json", result)
            if training.get("completed"):
                result["cells"][cell] = evaluate("final", cell, training["best_adapter_path"], training["best_step"])
            else:
                logger.error("Skipping untrained-cell evaluation after training failure: %s", cell)
            atomic_json(root / "result.json", result)
        result["completed"] = set(result["cells"]) == set(expected_cells) and all(
            result["training"].get(cell, {}).get("completed") for cell in training_cells
        )
        returncode = 0 if result["completed"] else 1
        set_phase(root, "completed" if result["completed"] else "incomplete", completed=result["completed"])
    except Exception:
        returncode = 1
        result["completed"] = False
        result["error"] = traceback.format_exc()
        (root / "failure.txt").write_text(result["error"])
        logger.exception("Factorial experiment stopped")
    except BaseException as error:
        try:
            state.interrupt(error)
        except BaseException:
            logger.exception("Could not persist interrupted driver state")
        raise
    state.finish(returncode)
    return {
        "returncode": returncode,
        "run_id": payload["run_id"],
        "remote_root": str(root),
        "files": collect_small_artifacts(root),
    }


@app.function(image=rollout_image, cpu=(2.0, 2.0), memory=(8192, 8192), timeout=600, retries=0)
def check_serving_api(model: str, revision: str) -> str:
    if MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Serving validation requires a pinned Qwen3 model")
    code = (
        "from competition.symbolic_regression.generate_thinking_vllm import engine_arguments,sampling_arguments; "
        "from competition.symbolic_regression.matrix_factorial_rollout import FactorialRolloutEngine; "
        "from vllm import SamplingParams; from vllm.engine.arg_utils import EngineArgs; "
        "from vllm.sampling_params import RequestOutputKind; "
        f"EngineArgs(**{{**engine_arguments({model!r},{revision!r},20261214),"
        "'logprobs_mode':'processed_logprobs'}); "
        "SamplingParams(**sampling_arguments(8,20261214,8192,{151645,151643}),"
        "output_kind=RequestOutputKind.FINAL_ONLY,logprobs=0); print('Factorial serving API passed')"
    )
    return subprocess.check_output(["python", "-c", code], cwd="/root", text=True)


@app.local_entrypoint()
def check_engine(model: str = "Qwen/Qwen3-32B"):
    logging.basicConfig(level=logging.INFO)
    if model not in MODEL_REVISIONS:
        raise ValueError("Choose a pinned Qwen3-14B or Qwen3-32B model")
    logger.info("%s", check_serving_api.remote(model, MODEL_REVISIONS[model]).strip())


@app.local_entrypoint()
def main(
    dataset: str,
    protocol: str,
    output: str,
    config: str = "competition/symbolic_regression/matrix-factorial-qwen3-32b.yaml",
    budget_dollars: float = 100,
    workspace: str = "pilancilab",
):
    logging.basicConfig(level=logging.INFO)
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    source, protocol_source = Path(dataset).resolve(), Path(protocol).resolve()
    workspace_context = modal.Workspace.from_context()
    rates = workspace_context.billing.rates()
    if workspace_context.name != workspace:
        raise ValueError("Authenticated Modal workspace differs from the requested workspace")
    pricing = {key: str(value) for key, value in rates.items()}
    budget = budget_contract(budget_dollars, pricing)
    protocol_manifest = json.loads((protocol_source / "manifest.json").read_text())
    if MODEL_REVISIONS.get(protocol_manifest.get("model")) != protocol_manifest.get("revision"):
        raise ValueError("Protocol must identify a supported pinned model")
    destination.mkdir(parents=True)
    run_id = uuid.uuid4().hex
    paths = [
        *(SOURCE / name for name in SOURCE_NAMES),
        Path(__file__),
        REPOSITORY / "competition/forecast_pilot/domain_formulas.py",
    ]
    payload = {
        "app_id": app.app_id,
        "run_id": run_id,
        "workspace_name": workspace_context.name,
        "model": protocol_manifest["model"],
        "revision": protocol_manifest["revision"],
        "expected_cells": list(protocol_manifest["cells"]),
        "config_yaml": Path(config).read_text(),
        "created_at_unix": time.time(),
        "deadline_unix": time.time() + budget["max_wall_seconds"],
        "budget_contract": budget,
        "dataset_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "protocol_manifest_sha256": hashlib.sha256((protocol_source / "manifest.json").read_bytes()).hexdigest(),
        "source_sha256": {
            str(path.relative_to(REPOSITORY)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
    }
    (destination / "launch.json").write_text(json.dumps(payload, indent=2) + "\n")
    for path in paths:
        copied = destination / "source" / path.relative_to(REPOSITORY)
        copied.parent.mkdir(parents=True, exist_ok=True)
        copied.write_bytes(path.read_bytes())
    with (destination / "collector.log").open("a") as log:
        collector = subprocess.Popen(
            [sys.executable, str(SOURCE / "matrix_factorial_collect.py"), "--run-dir", str(destination)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "MODAL_PROFILE": os.environ.get("MODAL_PROFILE", "pilancilab")},
        )
    (destination / "collector_process.json").write_text(
        json.dumps({"pid": collector.pid, "app_id": app.app_id}) + "\n"
    )
    with model_cache.batch_upload() as upload:
        upload.put_directory(source, f"/matrix-factorial/{run_id}/dataset")
        upload.put_directory(protocol_source, f"/matrix-factorial/{run_id}/protocol")
    call = run_experiment.spawn(payload)
    call_record = destination / "function_call.json.tmp"
    call_record.write_text(json.dumps({"call_id": call.object_id, "run_id": run_id, "app_id": app.app_id}) + "\n")
    call_record.replace(destination / "function_call.json")
    result = call.get()
    logger.info(
        "Factorial call finished: %s", json.dumps({key: value for key, value in result.items() if key != "files"})
    )
    if result["returncode"]:
        raise RuntimeError(f"Factorial experiment incomplete; collector will write {destination / 'RESULTS.txt'}")
