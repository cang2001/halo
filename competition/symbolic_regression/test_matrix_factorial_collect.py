"""Exercise the watchdog and recovery contract without network calls or GPU jobs."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.symbolic_regression import matrix_factorial_collect as collector


class FactorialCollectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.launch = {
            "run_id": "abc123",
            "app_id": "ap-Recorded",
            "deadline_unix": time.time() + 120,
            "budget_contract": {"maximum_gpu_hours": 12},
            "source_sha256": {"source.py": "a" * 64},
        }
        self.write("launch.json", self.launch)
        self.call = {"call_id": "fc-Existing", "run_id": "abc123", "app_id": "ap-Recorded"}
        self.write("function_call.json", self.call)
        self.result = {
            "run_id": "abc123",
            "remote_root": "/model-cache/matrix-factorial/abc123",
            "returncode": 0,
            "files": {"status.json": '{"completed":true}', "evaluations/original/summary.json": '{"accuracy":0.2}'},
        }
        self.stops, self.reports = [], []

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def stop(self, app):
        self.stops.append(app)
        return {"returncode": 0}

    def run_collector(self, **kwargs):
        return collector.collect(
            self.root, stop=self.stop, report=self.reports.append, recover=lambda _: ({}, {}), **kwargs
        )

    def test_collects_existing_call_then_stops_only_recorded_app_after_receipt(self):
        calls, timeouts = [], []

        def get(timeout):
            timeouts.append(timeout)
            return self.result

        def factory(identifier):
            calls.append(identifier)
            return SimpleNamespace(get=get)

        def stop(app):
            self.assertTrue((self.root / "collection.json").is_file())
            self.assertTrue((self.root / "evaluations/original/summary.json").is_file())
            return self.stop(app)

        result = collector.collect(self.root, call_factory=factory, stop=stop, report=self.reports.append)
        self.assertEqual(calls, ["fc-Existing"])
        self.assertEqual(timeouts, [30])
        self.assertEqual(self.stops, ["ap-Recorded"])
        self.assertEqual(result["collection"]["returncode"], 0)
        self.assertEqual(self.reports, [self.root])

    def test_can_start_before_call_file_and_poll_existing_call_without_relaunch(self):
        (self.root / "function_call.json").unlink()
        attempts = []

        def sleep(_):
            self.write("function_call.json", self.call)

        def get(timeout):
            attempts.append(timeout)
            if len(attempts) == 1:
                raise TimeoutError()
            return self.result

        result = self.run_collector(sleep=sleep, call_factory=lambda _: SimpleNamespace(get=get))
        self.assertIsNone(result["error"])
        self.assertEqual(len(attempts), 2)

    def test_watchdog_stops_app_even_while_result_rpc_is_blocked(self):
        self.launch["deadline_unix"] = time.time() + 0.1
        self.write("launch.json", self.launch)
        stopped = threading.Event()

        def stop(app):
            self.stops.append(app)
            stopped.set()
            return {"returncode": 0}

        def blocked_get(timeout):
            self.assertLessEqual(timeout, 0.1)
            self.assertTrue(stopped.wait(2), "The independent deadline thread failed to stop the app")
            raise TimeoutError()

        result = collector.collect(
            self.root,
            call_factory=lambda _: SimpleNamespace(get=blocked_get),
            stop=stop,
            recover=lambda _: ({}, {}),
            report=self.reports.append,
        )
        self.assertEqual(self.stops, ["ap-Recorded"])
        self.assertEqual(result["error"]["error_type"], "TimeoutError")
        self.assertEqual(json.loads((self.root / "budget_stop.json").read_text())["status"], "stopped")

    def test_missing_call_record_stops_app_after_bounded_wait(self):
        (self.root / "function_call.json").unlink()
        result = self.run_collector(call_wait=0, call_factory=lambda _: self.fail("Must not create a call"))
        self.assertEqual(self.stops, ["ap-Recorded"])
        self.assertIn("did not appear", result["error"]["message"])

    def test_failed_stop_remains_retryable_and_never_reports_success(self):
        attempts = []

        def stop(app):
            attempts.append(app)
            return {"returncode": 1 if len(attempts) <= 3 else 0}

        guard = collector.DeadlineGuard(self.root, self.launch, stop)
        assert guard.stop_recorded("global_deadline", budget=True)["status"] == "stop_failed"
        assert not guard.stopped and not guard.done.is_set()
        assert guard.stop_recorded("global_deadline", budget=True)["status"] == "stopped"
        assert guard.stopped and guard.done.is_set()
        assert attempts == [self.launch["app_id"]] * 4

    def test_canceled_call_recovers_partial_summaries_and_marks_terminal_status_unknown(self):
        def failed_get(timeout):
            raise RuntimeError("Call canceled")

        result = collector.collect(
            self.root,
            call_factory=lambda _: SimpleNamespace(get=failed_get),
            stop=self.stop,
            report=self.reports.append,
            recover=lambda _: ({"evaluations/original/summary.json": '{"metric":0.3}'}, {}),
        )
        self.assertTrue(result["collection"]["recovery_only"])
        self.assertEqual(result["collection"]["remote_terminal_status"], "unverified")
        self.assertFalse((self.root / "evaluations/grpo_only/summary.json").exists())
        self.assertEqual(result["collection"]["returncode"], 1)

    def test_path_traversal_rejected_and_raw_artifacts_filtered_before_writes(self):
        for name in ("../escape.json", "/absolute.json", "x\\bad.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                collector.save_result(
                    self.root, self.launch, {**self.result, "files": {"status.json": "{}", name: "{}"}}
                )
            self.assertFalse((self.root / "status.json").exists())
        result = collector.save_result(
            self.root,
            self.launch,
            {
                **self.result,
                "files": {
                    "status.json": "{}",
                    "rollouts/round.json": "private raw output",
                    "training/grpo_only/adapter/weights.safetensors": "weights",
                },
            },
        )
        self.assertEqual(set(result["artifacts_sha256"]), {"status.json"})
        self.assertEqual(len(result["excluded_artifacts"]), 2)
        self.assertFalse((self.root / "rollouts").exists())

    def test_symlink_parent_mismatched_identity_and_changed_launch_are_refused(self):
        (self.root / "evaluations").symlink_to(self.root / "elsewhere")
        for result in (
            {**self.result, "run_id": "other"},
            {**self.result, "remote_root": "/different"},
            {**self.result, "files": {"launch.json": "{}"}},
            self.result,
        ):
            with self.subTest(result=result), self.assertRaises(ValueError):
                collector.save_result(self.root, self.launch, result)

    def test_recovery_reads_only_known_small_files(self):
        paths = []

        def read_file(path):
            paths.append(path)
            if path.endswith("status.json"):
                yield b'{"status":"failed"}'
            else:
                raise FileNotFoundError(path)

        files, errors = collector.recover_files(
            self.launch, volume_factory=lambda: SimpleNamespace(read_file=read_file)
        )
        self.assertEqual(
            files,
            {
                "status.json": '{"status":"failed"}',
                "training/grpo_only/status.json": '{"status":"failed"}',
                "training/sft_grpo/status.json": '{"status":"failed"}',
            },
        )
        self.assertEqual(len(paths), len(collector.KNOWN_FILES))
        self.assertEqual(len(errors), len(collector.KNOWN_FILES) - 3)
        self.assertTrue(all(path.startswith("/matrix-factorial/abc123/") for path in paths))
        self.assertFalse(any("rollouts" in path or "adapter" in path for path in paths))

    def test_mismatched_call_record_cannot_stop_another_app(self):
        self.write("function_call.json", {**self.call, "app_id": "ap-Unrelated"})
        result = self.run_collector(call_factory=lambda _: self.fail("Mismatched call must not be read"))
        self.assertEqual(self.stops, ["ap-Recorded"])
        self.assertIsNotNone(result["error"])

    def test_intact_cached_terminal_receipt_skips_call_but_releases_app(self):
        collector.save_result(self.root, self.launch, self.result)
        result = self.run_collector(call_factory=lambda _: self.fail("A saved terminal call needs no RPC"))
        self.assertIsNone(result["error"])
        self.assertEqual(self.stops, ["ap-Recorded"])

    def test_recovery_receipts_poll_again_even_when_artifact_hashes_match(self):
        for flags in (
            {"recovery_only": True},
            {"remote_terminal_status": "unverified"},
            {"recovery_only": True, "remote_terminal_status": "unverified"},
        ):
            with self.subTest(flags=flags):
                receipt = collector.save_result(self.root, self.launch, self.result)
                self.write("collection.json", {**receipt, **flags})
                calls = []

                def factory(identifier, calls=calls):
                    calls.append(identifier)
                    return SimpleNamespace(get=lambda timeout: self.result)

                result = self.run_collector(call_factory=factory)
                self.assertEqual(calls, ["fc-Existing"])
                self.assertIsNone(result["error"])
                self.assertEqual(result["collection"]["remote_terminal_status"], "verified")
                self.assertFalse(result["collection"].get("recovery_only", False))

    def test_retry_after_failed_call_refreshes_partial_volume_artifacts(self):
        def failed_get(timeout):
            raise RuntimeError("Call canceled")

        for value in (0.3, 0.4):
            result = collector.collect(
                self.root,
                call_factory=lambda _: SimpleNamespace(get=failed_get),
                stop=self.stop,
                report=self.reports.append,
                recover=lambda _, value=value: (
                    {"evaluations/original/summary.json": json.dumps({"metric": value})}, {},
                ),
            )
            self.assertEqual(result["error"]["message"], "Call canceled")
            self.assertTrue(result["collection"]["recovery_only"])
            self.assertEqual(
                json.loads((self.root / "evaluations/original/summary.json").read_text())["metric"], value
            )

    def test_recovery_never_publishes_a_verified_receipt_even_before_final_write(self):
        receipts = []
        write = collector.atomic_text

        def capture(path, content):
            if path.name == "collection.json":
                receipts.append(json.loads(content))
            write(path, content)

        def failed_get(timeout):
            raise RuntimeError("Call canceled")

        with patch.object(collector, "atomic_text", capture):
            self.run_collector(call_factory=lambda _: SimpleNamespace(get=failed_get))
        self.assertTrue(receipts)
        self.assertTrue(all(receipt.get("recovery_only") for receipt in receipts))
        self.assertTrue(all(receipt["remote_terminal_status"] == "unverified" for receipt in receipts))


if __name__ == "__main__":
    unittest.main()
