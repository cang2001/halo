"""Enforce one shared spending allowance across training and application evaluation."""

import argparse
import fcntl
import json
import re
import subprocess
import time
from functools import partial
from pathlib import Path

from competition.symbolic_regression.real_data_budget import CombinedDeadlineGuard


def stop_app(modal_cli: str, app_id: str) -> dict:
    result = subprocess.run(
        [modal_cli, "app", "stop", "--profile", "pilancilab", "--yes", app_id],
        capture_output=True, text=True, timeout=60, check=False,
    )
    already_stopped = result.returncode == 1 and re.fullmatch(
        r"App is already stopped\. \((?:Finished|Stopped) at \d{4}-\d{2}-\d{2} "
        r"\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}(?: by '[^'\r\n]+')?\)\.", result.stderr.strip(),
    ) is not None
    return {
        "returncode": 0 if already_stopped else result.returncode,
        "cli_returncode": result.returncode, "already_stopped": already_stopped,
        "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modal-cli", required=True)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = CombinedDeadlineGuard(args.output, ledger, partial(stop_app, args.modal_cli))
        guard.start()
        (args.output / "ready.json").write_text(json.dumps({"started_at_unix": time.time()}) + "\n")
        while time.time() < ledger["jobs"]["evaluation"]["deadline_unix"]:
            if (args.output.parent / "generation-complete.json").exists():
                guard.stop_recorded("evaluation", "evaluation_generation_complete")
                break
            time.sleep(5)
        guard.join()


if __name__ == "__main__":
    main()
