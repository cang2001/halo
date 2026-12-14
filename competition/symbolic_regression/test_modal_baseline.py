"""Pure launcher checks; run with the existing Modal SDK, without launching a function."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    from competition.symbolic_regression.modal_baseline import (
        MODEL_REVISIONS,
        attach_verified_adapter,
        generation_command,
        validate_request_model,
        verify_adapter,
    )
except ModuleNotFoundError as error:
    if error.name != "modal":
        raise
    raise unittest.SkipTest("Launcher tests require the existing Modal SDK environment") from error


class ModalBaselineTests(unittest.TestCase):
    def test_32b_command_preserves_original_sampling_options_and_seed(self):
        model = "Qwen/Qwen3-32B"
        revision = MODEL_REVISIONS[model]
        options = {
            "model": model,
            "adapter": "/model-cache/adapter",
            "batch-size": 8,
            "max-new-tokens": 128,
            "greedy": False,
            "temperature": 1.0,
            "top-p": 1.0,
            "top-k": 0,
        }
        command = generation_command(Path("requests.json"), Path("output.json"), revision, 8, 20261212, options)
        expected = {
            "--model": model,
            "--revision": revision,
            "--seed": "20261212",
            "--samples": "8",
            "--batch-size": "8",
            "--max-new-tokens": "128",
            "--temperature": "1.0",
            "--top-p": "1.0",
            "--top-k": "0",
        }
        for key, value in expected.items():
            self.assertEqual(command[command.index(key) + 1], value)
        self.assertNotIn("--greedy", command)
        self.assertNotIn("--thinking", command)
        thinking_command = generation_command(
            Path("requests.json"), Path("output.json"), revision, 8, 20261212, {**options, "thinking": True}
        )
        self.assertIn("--thinking", thinking_command)
        request = json.dumps({"model": model, "revision": revision, "samples_per_task": 8, "tasks": []})
        validate_request_model(request, model, revision, 8)
        with self.assertRaises(ValueError):
            validate_request_model(request, "Qwen/Qwen3-14B", MODEL_REVISIONS["Qwen/Qwen3-14B"], 8)
        with self.assertRaises(ValueError):
            generation_command(Path("requests.json"), Path("output.json"), revision, 8, 20261212, {"seed": 0})

    def test_adapter_pin_and_hashes_are_verified_and_attached_without_changing_rows(self):
        model = "Qwen/Qwen3-32B"
        revision = MODEL_REVISIONS[model]
        with tempfile.TemporaryDirectory() as temporary:
            adapter = Path(temporary)
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": model, "revision": None})
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter weight fixture")
            hashes = {
                name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
                for name in ("adapter_config.json", "adapter_model.safetensors")
            }
            provenance = {"model": model, "revision": revision, "global_step": 64, "files": hashes}
            (adapter / "numeracy_provenance.json").write_text(json.dumps(provenance))
            verified = verify_adapter(adapter, model, revision)
            output = adapter / "generations.json"
            rows = [{"id": "frozen", "sample": 0, "completion": "3", "seed": 20261212}]
            result = {
                "rows": rows,
                "adapter": {
                    "files_sha256": {
                        **hashes,
                        "numeracy_provenance.json": verified["record_sha256"],
                    }
                },
            }
            output.write_text(json.dumps(result))
            attach_verified_adapter(output, verified)
            attached = json.loads(output.read_text())
            self.assertEqual(attached["rows"], rows)
            self.assertEqual(attached["adapter"]["verified_numeracy_provenance"]["record"], provenance)
            (adapter / "adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_adapter(adapter, model, revision)
            with self.assertRaises(ValueError):
                verify_adapter(adapter, "Qwen/Qwen3-14B", MODEL_REVISIONS["Qwen/Qwen3-14B"])


if __name__ == "__main__":
    unittest.main()
