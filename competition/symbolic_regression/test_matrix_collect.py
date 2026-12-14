"""Recovery and filesystem safety checks without network access or a Modal job."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from competition.symbolic_regression import matrix_collect as collector


class MatrixCollectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        self.manifest = {"call_id": "fc-existing", "run_id": "abc123"}
        (self.run / "function_call.json").write_text(json.dumps(self.manifest))
        self.result = {
            "run_id": "abc123",
            "remote_root": "/model-cache/matrix-grpo/abc123",
            "returncode": 0,
            "files": {
                "result.json": json.dumps(
                    {
                        "completed": True,
                        "training": {
                            "completed": True,
                            "optimizer_steps": 16,
                            "adapter_path": "/model-cache/matrix-grpo/abc123/training/adapter",
                        },
                    }
                ),
                "training/training_result.json": json.dumps(
                    {
                        "completed": True,
                        "optimizer_steps": 16,
                        "fresh_rollout_rounds": 4,
                        "adapter_weights_changed": True,
                    }
                ),
                "training/training_config.json": json.dumps(
                    {
                        "model": "Qwen/Qwen3-32B",
                        "revision": "pinned",
                        "initial_adapter": "/model-cache/initial/adapter",
                    }
                ),
            },
        }

    def test_recovers_only_existing_call_and_idempotently_verifies_local_artifacts(self):
        calls = []

        def factory(identifier):
            calls.append(identifier)
            return SimpleNamespace(get=lambda: self.result)

        receipt = collector.collect(self.run, call_factory=factory)
        self.assertEqual(calls, ["fc-existing"])
        self.assertEqual(receipt["returncode"], 0)
        self.assertIn("COMPLETED", (self.run / "RESULTS.txt").read_text())
        collector.collect(self.run, call_factory=lambda _: self.fail("An intact collection must not call Modal again"))
        (self.run / "training/training_result.json").write_text("corrupted")
        collector.collect(self.run, call_factory=factory)
        self.assertEqual(calls, ["fc-existing", "fc-existing"])
        self.assertEqual(json.loads((self.run / "training/training_result.json").read_text())["optimizer_steps"], 16)

    def test_unsafe_paths_and_weights_are_rejected_before_any_remote_files_are_written(self):
        for name in (
            "../escape.json",
            "/absolute.json",
            "a/../../escape.txt",
            "a\\escape.json",
            "a//b.json",
            "adapter/weights.json",
            "checkpoints/state.json",
            "model.safetensors",
            "function_call.json",
        ):
            with self.subTest(name=name):
                payload = {**self.result, "files": {"safe.json": "{}", name: "{}"}}
                with self.assertRaises(ValueError):
                    collector.validate_result(self.run, self.manifest, payload)
                self.assertFalse((self.run / "safe.json").exists())

    def test_symlink_parent_and_target_are_refused(self):
        outside = self.run / "outside"
        outside.mkdir()
        (self.run / "link").symlink_to(outside, target_is_directory=True)
        (self.run / "target.json").symlink_to(outside / "target.json")
        for name in ("link/result.json", "target.json"):
            with self.assertRaises(ValueError):
                collector.safe_artifact_path(self.run, name)

    def test_retrieval_failure_is_not_reported_as_training_failure_and_can_be_retried(self):
        def unavailable(_):
            raise TimeoutError("temporary read failure")

        with self.assertRaises(TimeoutError):
            collector.collect(self.run, call_factory=unavailable)
        report = (self.run / "RESULTS.txt").read_text()
        self.assertIn("completion could not be established", report)
        self.assertNotIn("COMPLETED:", report)
        collector.collect(self.run, call_factory=lambda _: SimpleNamespace(get=lambda: self.result))
        self.assertIn("COMPLETED:", (self.run / "RESULTS.txt").read_text())

    def test_remote_failure_and_missing_after_metrics_are_reported_honestly(self):
        payload = {
            **self.result,
            "returncode": 1,
            "files": {
                "failure.txt": "No group-relative learning signal",
                "training/training_result.json": json.dumps(
                    {"completed": False, "stop_reason": "two_consecutive_rounds_without_reward_variation"}
                ),
                "before/summary.json": json.dumps(
                    {
                        "all_tasks": {
                            "tasks": 9,
                            "candidates": 72,
                            "mean_all8_test_coverage_1pct": 0.2,
                            "mean_selected_test_coverage_1pct": 0.3,
                            "valid_candidate_fraction": 0.5,
                            "mean_all8_test_nmse": None,
                            "mean_valid_candidates_test_nmse": 1.5,
                            "candidates_without_test_metrics": 36,
                            "truncated_candidates": 10,
                            "thinking_unclosed_candidates": 12,
                            "tasks_selected_test_failure": 1,
                            "tasks_without_selected_formula": 2,
                        },
                        "test_status_counts": {"evaluated": 36, "invalid_candidate": 35, "test_numerical_failure": 1},
                    }
                ),
            },
        }
        collector.collect(self.run, call_factory=lambda _: SimpleNamespace(get=lambda: payload))
        report = (self.run / "RESULTS.txt").read_text()
        self.assertIn("FAILED:", report)
        self.assertIn("20.000% before -> unavailable after", report)
        self.assertIn("all-eight NMSE: None", report)
        self.assertIn("not arithmetic exact-answer accuracy", report)
        self.assertIn("no convergence or broader generalization claim", report)
        self.assertIn("truncated candidates: 10", report)
        self.assertIn("selected-formula test failures: 1", report)
        self.assertIn("evaluated=36, invalid=35, numerical failures=1", report)

    def test_mismatched_run_and_changed_launch_provenance_are_refused(self):
        with self.assertRaises(ValueError):
            collector.validate_result(self.run, self.manifest, {**self.result, "run_id": "other"})
        (self.run / "launch.json").write_text('{"source":"frozen"}')
        with self.assertRaises(ValueError, msg="Launch provenance may not be overwritten"):
            collector.validate_result(
                self.run, self.manifest, {**self.result, "files": {"launch.json": '{"source":"changed"}'}}
            )


if __name__ == "__main__":
    unittest.main()
