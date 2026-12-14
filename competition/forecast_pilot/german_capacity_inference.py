"""Prefetch one pinned German capacity checkpoint while the current checkpoint runs."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _start(spec, root, journal, progress):
    cache = root / spec["label"]
    cache.mkdir()
    row = {**spec, "status": "downloading"}
    journal.append(row)
    progress.put({"downloads": journal})
    proc = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            spec["hub_id"],
            spec["revision"],
            str(cache),
        ],
        stdin=subprocess.DEVNULL,
    )
    return proc, cache, row


def snapshots(specs, root, deadline, progress, journal):
    """Yield exact local snapshots in order and terminate any pending download when closed."""
    pending = None
    try:
        for index, spec in enumerate(specs):
            if time.time() >= deadline:
                raise TimeoutError("The capacity deadline elapsed before the next download.")
            if pending is None:
                pending = _start(spec, root, journal, progress)
            proc, cache, row = pending
            code = proc.wait(timeout=max(0, deadline - time.time()))
            pending = None
            marker = cache / "transfer.json"
            if marker.is_file():
                row.update(json.loads(marker.read_bytes()))
            snapshot = cache / ("models--" + spec["hub_id"].replace("/", "--")) / "snapshots" / spec["revision"]
            if code or row["status"] != "downloaded" or not snapshot.is_dir():
                row.update(status="failed", exit_code=code)
                snapshot = None
            progress.put({"downloads": journal})
            if index + 1 < len(specs):
                pending = _start(specs[index + 1], root, journal, progress)
            yield spec, snapshot
            shutil.rmtree(cache)
    finally:
        if pending is not None:
            proc, _, row = pending
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=3)
            row.update(status="stopped", exit_code=proc.returncode)
            progress.put({"downloads": journal})


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    hub_id, revision, directory = sys.argv[1:]
    started = time.monotonic()
    record = {}
    try:
        pinned = snapshot_download(
            hub_id,
            revision=revision,
            cache_dir=directory,
            token=False,
            max_workers=6,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.model",
                "merges.txt",
                "tokenizer.*",
                "model*.safetensors",
            ],
        )
        snapshot = Path(pinned)
        weights = list(snapshot.glob("model*.safetensors"))
        if snapshot.name != revision or not weights:
            raise ValueError("The public checkpoint revision or safetensors shards did not match.")
        record.update(
            status="downloaded", shard_count=len(weights), weight_file_bytes=sum(f.stat().st_size for f in weights)
        )
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise SystemExit(1) from None
    finally:
        record["seconds"] = time.monotonic() - started
        (Path(directory) / "transfer.json").write_text(json.dumps(record), encoding="utf-8")
