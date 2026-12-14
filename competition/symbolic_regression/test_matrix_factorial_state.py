"""Exercise interrupted orchestration without submitting cloud work."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from competition.symbolic_regression import matrix_factorial_state
from competition.symbolic_regression.matrix_factorial_state import (
    ExperimentState,
    publish_evaluation,
    recover_training_arm,
)


@pytest.fixture
def launch():
    return {
        "run_id": "recorded", "app_id": "ap-Recorded", "deadline_unix": 5000,
        "budget_contract": {"budget_dollars": 100}, "config_yaml": "seed: 7\n",
        "source_sha256": {"source.py": "frozen"},
    }


def state_at(root, launch, clock=100):
    return ExperimentState(root, launch, lambda: None, clock=lambda: clock)


def no_call(*args, **kwargs):
    pytest.fail("Replay unexpectedly launched or reconnected work")


def test_interrupted_driver_reuses_stages_allocation_and_existing_child(tmp_path, launch):
    generations, submissions, reconnects, allocations = [], [], [], []
    completed = {"completed": True, "cell": "grpo_only", "optimizer_steps": 32}
    calls = 0

    def get(timeout):
        nonlocal calls
        calls += 1
        assert timeout == (4900 if calls == 1 else 4000)
        if calls == 1:
            raise KeyboardInterrupt("worker interrupted")
        return completed

    call = SimpleNamespace(object_id="fc-Existing", get=get)

    def spawn():
        submissions.append(call.object_id)
        assert json.loads((tmp_path / "training/grpo_only/call.json").read_text())["phase"] == "submitting"
        return call

    def reconnect(identifier):
        reconnects.append(identifier)
        return call

    def stages(state):
        for stage in ("preflight", "final"):
            for cell in ("original", "cookbook_sft"):
                request = {"stage": stage, "cell": cell, "seed": 7}

                def compute(directory, stage=stage, cell=cell):
                    generations.append((stage, cell))
                    return {"cell": cell, "stage": stage}, 200

                state.evaluate(stage, cell, request, compute)

        def allocate():
            allocations.append(True)
            return {"max_runtime_seconds_per_arm": 1000}

        return state.allocate(allocate)

    state = state_at(tmp_path, launch)
    (tmp_path / "progress.json").write_text('{"phase":"training_grpo_only"}')
    configuration = {"cell": "grpo_only", "max_runtime_seconds": stages(state)["max_runtime_seconds_per_arm"]}
    with pytest.raises(KeyboardInterrupt) as interrupted:
        state.train("grpo_only", configuration, spawn, no_call, lambda: None)
    state.interrupt(interrupted.value)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["terminal"] is False and "returncode" not in status
    assert status["interrupted_phase"] == "training_grpo_only"
    assert "KeyboardInterrupt: worker interrupted" in status["traceback"]
    assert state.result["training"] == {}

    replay = state_at(tmp_path, launch, clock=1000)
    assert replay.terminal_returncode() is None
    assert stages(replay) == {"max_runtime_seconds_per_arm": 1000}
    assert replay.train("grpo_only", configuration, no_call, reconnect, lambda: None) == completed
    assert len(generations) == 4
    assert submissions == reconnects == ["fc-Existing"]
    assert allocations == [True]
    assert json.loads((tmp_path / "launch.json").read_text())["deadline_unix"] == 5000

    # A second replay uses the durable child result even after the global deadline.
    finished_child = state_at(tmp_path, launch, clock=6000)
    assert finished_child.train("grpo_only", configuration, no_call, no_call, no_call) == completed


@pytest.mark.parametrize("field", ["deadline_unix", "config_yaml", "source_sha256", "app_id"])
def test_replay_rejects_changed_frozen_launch_without_overwriting_it(tmp_path, launch, field):
    state_at(tmp_path, launch)
    changed = deepcopy(launch)
    changed[field] = "different"
    with pytest.raises(ValueError, match="different frozen launch"):
        state_at(tmp_path, changed)
    assert json.loads((tmp_path / "launch.json").read_text()) == launch


def test_ambiguous_submission_is_not_resubmitted(tmp_path, launch):
    state = state_at(tmp_path, launch)
    submitted = []

    def spawn():
        submitted.append(True)
        raise KeyboardInterrupt("result lost after server accepted submission")

    with pytest.raises(KeyboardInterrupt):
        state.train("grpo_only", {"seed": 7}, spawn, no_call, no_call)
    replay = state_at(tmp_path, launch)
    with pytest.raises(RuntimeError, match="submission outcome is unknown"):
        replay.train("grpo_only", {"seed": 7}, no_call, no_call, no_call)
    assert submitted == [True]


def test_legacy_training_state_without_call_record_cannot_be_restarted(tmp_path, launch):
    directory = tmp_path / "training/grpo_only"
    directory.mkdir(parents=True)
    (directory / "training_config.json").write_text("{}")
    state = state_at(tmp_path, launch)
    with pytest.raises(RuntimeError, match="no recorded child call"):
        state.train("grpo_only", {"seed": 7}, no_call, no_call, no_call)


def test_recorded_child_cannot_be_reused_with_different_config(tmp_path, launch):
    state = state_at(tmp_path, launch)

    def get(timeout):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        state.train("grpo_only", {"seed": 7}, lambda: SimpleNamespace(object_id="fc-Saved", get=get), no_call, no_call)
    with pytest.raises(ValueError, match="different training configuration"):
        state_at(tmp_path, launch).train("grpo_only", {"seed": 8}, no_call, no_call, no_call)


def test_reused_evaluation_requires_matching_request_and_untouched_summary(tmp_path, launch):
    state = state_at(tmp_path, launch)
    state.evaluate("final", "original", {"seed": 7}, lambda _: ({"coverage": 0.1}, 200))
    with pytest.raises(ValueError, match="different frozen request"):
        state.evaluate("final", "original", {"seed": 8}, no_call)
    (tmp_path / "evaluations/original/summary.json").write_text('{"coverage": 0.9}')
    with pytest.raises(ValueError, match="differs from its receipt"):
        state.evaluate("final", "original", {"seed": 7}, no_call)


def test_interruption_after_summary_publication_does_not_block_scoring_replay(tmp_path, launch, monkeypatch):
    original_write = matrix_factorial_state.atomic_json
    interrupted, generations, scorings = [], [], []

    def write(path, value):
        if path.name == "evaluation_receipt.json" and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt("interrupted before completion receipt")
        original_write(path, value)

    monkeypatch.setattr(matrix_factorial_state, "atomic_json", write)

    def compute(directory):
        rollout = directory / "rollouts.json"
        if not rollout.exists():
            generations.append(True)
            rollout.write_text('{"frozen":"response"}')

        def score(output):
            # The real scorer refuses any previously committed scoring output.
            assert not (output / "selections.json").exists()
            assert not (output / "summary.json").exists()
            scorings.append(True)
            summary = {"coverage": 0.1}
            original_write(output / "selections.json", {"sample": 0})
            original_write(output / "summary.json", summary)
            return summary

        return publish_evaluation(directory, score), 200

    state = state_at(tmp_path, launch)
    with pytest.raises(KeyboardInterrupt):
        state.evaluate("final", "original", {"seed": 7}, compute)
    assert (tmp_path / "evaluations/original/summary.json").exists()
    replay = state_at(tmp_path, launch)
    assert replay.evaluate("final", "original", {"seed": 7}, compute) == ({"coverage": 0.1}, 200)
    assert generations == [True]
    assert len(scorings) == 2
    assert replay.evaluate("final", "original", {"seed": 7}, no_call) == ({"coverage": 0.1}, 200)


def test_interrupted_scorer_uses_a_new_staging_directory_on_retry(tmp_path):
    attempts = []

    def score(output):
        assert not (output / "selections.json").exists()
        attempts.append(output)
        (output / "selections.json").write_text("{}")
        if len(attempts) == 1:
            raise KeyboardInterrupt("partial score")
        (output / "summary.json").write_text("{}")
        return {}

    with pytest.raises(KeyboardInterrupt):
        publish_evaluation(tmp_path, score)
    assert publish_evaluation(tmp_path, score) == {}
    assert attempts[0] != attempts[1]
    assert (attempts[0] / "selections.json").exists()


def test_only_verified_terminal_result_is_reusable_after_deadline(tmp_path, launch):
    state = state_at(tmp_path, launch)
    state.save_result()
    (tmp_path / "status.json").write_text('{"returncode":1,"finished_at_unix":123}')
    assert state.terminal_returncode() is None
    state.result["completed"] = True
    state.finish(0)
    assert state_at(tmp_path, launch, clock=6000).terminal_returncode() == 0
    result = json.loads((tmp_path / "result.json").read_text())
    result["completed"] = False
    (tmp_path / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="differs from its completion record"):
        state_at(tmp_path, launch).terminal_returncode()


def test_failed_child_result_is_not_restarted_on_replay(tmp_path, launch):
    failure = {"completed": False, "cell": "grpo_only", "stop_reason": "interrupted"}
    state = state_at(tmp_path, launch)
    state.train(
        "grpo_only", {}, lambda: SimpleNamespace(object_id="fc-Failed", get=lambda timeout: failure),
        no_call, lambda: None,
    )
    assert state_at(tmp_path, launch).train("grpo_only", {}, no_call, no_call, no_call) == failure


def test_expired_original_deadline_prevents_new_work(tmp_path, launch):
    state = state_at(tmp_path, launch, clock=6000)
    with pytest.raises(TimeoutError, match="Original experiment deadline"):
        state.evaluate("final", "original", {}, no_call)
    with pytest.raises(TimeoutError, match="Original experiment deadline"):
        state.allocate(no_call)
    with pytest.raises(TimeoutError, match="Original experiment deadline"):
        state.train("grpo_only", {}, no_call, no_call, no_call)
    assert not (tmp_path / "training/grpo_only/call.json").exists()


def test_existing_child_can_be_polled_without_waiting_after_deadline(tmp_path, launch):
    state = state_at(tmp_path, launch)

    def interrupted_get(timeout):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        state.train(
            "grpo_only", {}, lambda: SimpleNamespace(object_id="fc-Recorded", get=interrupted_get), no_call, no_call,
        )

    def get(timeout):
        assert timeout == 0
        return {"cell": "grpo_only", "completed": True}

    replay = state_at(tmp_path, launch, clock=6000)
    assert replay.train(
        "grpo_only", {}, no_call, lambda _: SimpleNamespace(get=get), lambda: None,
    )["completed"] is True


def test_training_child_redelivery_returns_terminal_result_without_restart(tmp_path):
    config = {"cell": "grpo_only", "model": "pinned-model", "revision": "pinned-revision", "seed": 7}
    result = {**config, "completed": True, "best_step": 32}
    assert recover_training_arm(tmp_path, config) is None
    (tmp_path / "training_config.json").write_text(json.dumps({**config, "trainer_arguments": {}}))
    (tmp_path / "training_result.json").write_text(json.dumps(result))
    assert recover_training_arm(tmp_path, config) == result
    with pytest.raises(ValueError, match="different configuration"):
        recover_training_arm(tmp_path, {**config, "seed": 8})
    assert not (tmp_path / "arm_failure.json").exists()


def test_training_child_redelivery_preserves_interruption_and_refuses_optimizer_restart(tmp_path):
    config = {"cell": "grpo_only", "seed": 7}
    interrupted = {"error_type": "KeyboardInterrupt", "optimizer_steps": 16, "message": "preempted"}
    (tmp_path / "training_config.json").write_text(json.dumps(config))
    (tmp_path / "training_interruption.json").write_text(json.dumps(interrupted))
    result = recover_training_arm(tmp_path, config)
    assert result["completed"] is False
    assert result["stop_reason"] == "interrupted_training_resume_unsupported"
    assert result["interruption"] == interrupted
    assert json.loads((tmp_path / "training_interruption.json").read_text()) == interrupted
    assert not (tmp_path / "arm_failure.json").exists()
