"""Run the Number Cookbook SFT stage of the 14B study on one Modal H200 and keep its adapter on the model volume.

The trainer is ``sft_convergence.train`` unchanged; this file only ships the frozen data and the sources to the
image, so the stage can be rerun in any workspace that has the ``halo-symbolic-regression-models`` volume.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
SOURCE = Path(__file__).parent
SOURCE_NAMES = ("__init__.py", "numeracy_data.py", "sft_train.py", "sft_convergence.py")
MODEL, REVISION = "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/model-cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__), "/root/modal_numeracy_sft.py")
)
for name in SOURCE_NAMES:
    image = image.add_local_file(SOURCE / name, f"/root/competition/symbolic_regression/{name}")

app = modal.App("halo-numeracy-sft", include_source=False)
model_cache = modal.Volume.from_name("halo-symbolic-regression-models", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", cpu=16, memory=131072, timeout=7200, volumes={"/model-cache": model_cache})
def train(train_jsonl: bytes, validation_jsonl: bytes, run: str, epochs: int, seed: int) -> dict:
    """Train on the frozen rows and return the trainer's final record; the adapter stays on the volume."""
    data = Path("/tmp/numeracy")
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.jsonl").write_bytes(train_jsonl)
    (data / "validation.jsonl").write_bytes(validation_jsonl)
    output = Path("/model-cache/convergence") / run
    command = [
        sys.executable, "-m", "competition.symbolic_regression.sft_convergence", "train",
        "--model", MODEL, "--revision", REVISION, "--output", str(output),
        "--train", str(data / "train.jsonl"), "--validation", str(data / "validation.jsonl"),
        "--max-epochs", str(epochs), "--seed", str(seed),
    ]  # fmt: skip
    completed = subprocess.run(command, cwd="/root", capture_output=True, text=True, check=False)
    model_cache.commit()
    if completed.returncode:
        raise RuntimeError(f"SFT failed:\n{completed.stdout[-4000:]}\n{completed.stderr[-8000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


@app.local_entrypoint()
def main(dataset: str, run: str, epochs: int = 5, seed: int = 20261213):
    """Train the SFT stage from an exported Number Cookbook folder and write the result beside it."""
    logging.basicConfig(level=logging.INFO)
    folder = Path(dataset)
    result = train.remote(
        (folder / "train.jsonl").read_bytes(), (folder / "validation.jsonl").read_bytes(), run, epochs, seed
    )
    (folder / f"sft-{run}.json").write_text(json.dumps(result, indent=2))
    logger.info("Adapter at /model-cache/convergence/%s/adapter: %s", run, json.dumps(result)[:400])
