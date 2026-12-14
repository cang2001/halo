"""Score Qwen3-14B, with or without a policy adapter, on the ten real regression datasets in one command.

Runs in Halo's ``vllm-0.32.0`` image on one GPU with 141 GB or more (H200). It downloads and verifies the ten pinned
public sources, freezes the prompts for ``--seed``, samples eight thinking completions per dataset with vLLM, fits
each formula's constants on the prompt rows, picks one formula per dataset on validation rows and reports test NMSE.
The seed fixes both the fitting rows shown in each prompt and the sampling, so three seeds give three resampled runs.
"""

import argparse
import json
import logging
from pathlib import Path

from transformers import AutoTokenizer

from competition.forecast_pilot.suite_data import load_suite
from competition.symbolic_regression import real_data_evaluate, real_data_protocol
from competition.symbolic_regression.matrix_factorial_rollout import FactorialRolloutEngine
from competition.symbolic_regression.matrix_rollout import verify_policy

logger = logging.getLogger(__name__)
MODEL, REVISION = "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"


def resolve_adapter(adapter: str) -> Path | None:
    """Return a local adapter folder, downloading a Hugging Face repo ID first; ``none`` means the base model."""
    if adapter.lower() == "none":
        return None
    if Path(adapter).is_dir():
        return Path(adapter).resolve()
    from huggingface_hub import snapshot_download  # noqa: PLC0415  (only needed for a Hub adapter)

    return Path(snapshot_download(adapter))


def run(adapter: str, seed: int, output: Path, cache: Path) -> dict:
    """Build the prompts, sample, score and return the per-dataset and mean test NMSE."""
    output.mkdir(parents=True, exist_ok=True)
    for name in real_data_protocol.TASKS:
        load_suite(name, cache, include_test=True)  # downloads and hash-checks the pinned source once
    prompts = output / f"prompts-seed-{seed}"
    if not prompts.exists():
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        real_data_protocol.prepare(cache, prompts, tokenizer=tokenizer, seed=seed)
    manifest = json.loads((prompts / "manifest.json").read_text())
    rows = [json.loads(line) for line in (prompts / manifest["rows"]["file"]).read_text().splitlines() if line]
    policy = resolve_adapter(adapter)
    cell = "original" if policy is None else "sft_grpo"
    request = {
        "model": MODEL, "revision": REVISION, "round": f"real-{cell}", "policy_step": 0 if policy is None else 1,
        "adapter_path": str(policy) if policy else None,
        "adapter_files_sha256": verify_policy(policy, MODEL, REVISION) if policy else {},
        "tasks": [{"id": row["task_id"], "prompt": row["prompt"]} for row in rows],
        "samples": 8, "seed": seed, "thinking": True, "max_new_tokens": 8192, "max_prompt_tokens": 24576,
    }  # fmt: skip
    response = FactorialRolloutEngine(model=MODEL, revision=REVISION, seed=seed).generate(request)
    (output / f"{cell}-seed-{seed}.json").write_text(json.dumps(response))
    summary = real_data_evaluate.evaluate_response(prompts, response, output / f"scores-{cell}-seed-{seed}", cell)
    result = {
        "adapter": adapter,
        "seed": seed,
        "mean_test_nmse": summary["all_tasks"]["mean_selected_nmse"],
        "nmse": {task["source_task"]: (task["selected_test"] or {}).get("nmse") for task in summary["tasks"]},
    }
    (output / f"result-{cell}-seed-{seed}.json").write_text(json.dumps({**result, "summary": summary}, indent=2))
    return result


def main() -> None:
    """Parse the command line and print the result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="none", help="local adapter folder, Hugging Face repo ID, or none")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output", type=Path, default=Path("/tmp/sr-eval"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/sr-eval-sources"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(args.adapter, args.seed, args.output, args.cache)), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
