"""Verify pinned model identity through native rollout construction and policy provenance."""

from types import SimpleNamespace

import pytest

from competition.symbolic_regression import matrix_factorial_rollout as factorial
from competition.symbolic_regression import matrix_rollout as rollout
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS, atomic_json, file_sha256
from competition.symbolic_regression.test_generate_thinking_vllm import Tokenizer, completion


@pytest.fixture
def native(monkeypatch):
    recorded = SimpleNamespace(arguments=[], generation_configs=[], queued=[])

    class Engine:
        def __init__(self):
            self.pending = []

        def get_tokenizer(self):
            return Tokenizer()

        def add_request(self, identifier, prompt, parameters, **kwargs):
            recorded.queued.append((identifier, prompt, parameters, kwargs))
            self.pending.append((identifier, prompt))

        def has_unfinished_requests(self):
            return bool(self.pending)

        def step(self):
            replies = []
            for identifier, prompt in self.pending:
                outputs = [completion([11, 99, 101, 2], index=index) for index in range(8)]
                for item in outputs:
                    item.logprobs = [{token: SimpleNamespace(logprob=-0.2)} for token in item.token_ids]
                replies.append(SimpleNamespace(
                    finished=True, request_id=identifier, prompt_token_ids=prompt["prompt_token_ids"], outputs=outputs,
                ))
            self.pending.clear()
            return replies

    def arguments(**kwargs):
        recorded.arguments.append(kwargs)
        return kwargs

    def generation_config(model, *, revision):
        recorded.generation_configs.append((model, revision))
        return SimpleNamespace(eos_token_id=[2])

    modules = {
        "vllm": SimpleNamespace(
            LLMEngine=SimpleNamespace(from_engine_args=lambda _: Engine()), SamplingParams=lambda **kwargs: kwargs,
        ),
        "vllm.engine.arg_utils": SimpleNamespace(EngineArgs=arguments),
        "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *args: args),
        "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")),
        "transformers": SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=generation_config)),
    }
    monkeypatch.setattr(rollout.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(rollout.importlib.metadata, "version", lambda name: "0.32.0")
    return recorded


def write_adapter(path, model):
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(b"test adapter weights")
    atomic_json(path / "adapter_config.json", {
        "base_model_name_or_path": model, "revision": None, "r": 128, "peft_type": "LORA", "bias": "none",
    })
    atomic_json(path / "numeracy_provenance.json", {
        "model": model, "revision": MODEL_REVISIONS[model],
        "files": {
            name: file_sha256(path / name) for name in ("adapter_config.json", "adapter_model.safetensors")
        },
    })
    return rollout.verify_policy(path, model, MODEL_REVISIONS[model])


def request_for(model, max_tokens, adapter=None, hashes=None):
    return {
        "model": model, "revision": MODEL_REVISIONS[model], "round": "preflight", "policy_step": 0,
        "adapter_path": str(adapter) if adapter else None, "adapter_files_sha256": hashes or {},
        "samples": 8, "seed": 123, "max_new_tokens": max_tokens, "max_prompt_tokens": 24576, "thinking": True,
        "tasks": [{"id": "matrix-a", "prompt": [{"role": "user", "content": "1 2\n3 4"}]}],
    }


@pytest.mark.parametrize("model", list(MODEL_REVISIONS))
@pytest.mark.parametrize("engine_type,max_tokens,with_adapter", [
    (rollout.SymbolicRolloutEngine, 4096, True),
    (factorial.FactorialRolloutEngine, 8192, True),
    (factorial.FactorialRolloutEngine, 8192, False),
])
def test_constructor_generation_and_provenance_keep_the_configured_model(
    tmp_path, native, model, engine_type, max_tokens, with_adapter,
):
    revision = MODEL_REVISIONS[model]
    adapter = tmp_path / "adapter" if with_adapter else None
    hashes = write_adapter(adapter, model) if adapter else {}
    engine = engine_type(model=model, revision=revision, seed=123)
    response = engine.generate(request_for(model, max_tokens, adapter, hashes))

    assert (engine.model, engine.revision) == (model, revision)
    assert native.generation_configs == [(model, revision)]
    assert native.arguments[0]["model"] == native.arguments[0]["tokenizer"] == model
    assert native.arguments[0]["revision"] == native.arguments[0]["tokenizer_revision"] == revision
    assert (response["model"], response["revision"]) == (model, revision)
    assert response["adapter_files_sha256"] == hashes
    assert response["engine"]["arguments"]["model"] == model
    assert len(response["rows"]) == 8
    assert all(row["final_answer"] == "7" and row["thinking_closed"] for row in response["rows"])
    assert native.queued[0][2]["max_tokens"] == max_tokens
    assert native.queued[0][2]["n"] == 8
    lora = native.queued[0][3]["lora_request"]
    assert (lora is not None) == with_adapter
    if with_adapter:
        assert lora[-1] == str(adapter)


@pytest.mark.parametrize("engine_type,max_tokens", [
    (rollout.SymbolicRolloutEngine, 4096), (factorial.FactorialRolloutEngine, 8192),
])
def test_engine_rejects_a_different_supported_model_before_policy_loading(tmp_path, native, engine_type, max_tokens):
    configured = "Qwen/Qwen3-14B"
    engine = engine_type(model=configured, revision=MODEL_REVISIONS[configured])
    request = request_for("Qwen/Qwen3-32B", max_tokens, tmp_path / "not-loaded", {"weights": "hash"})
    with pytest.raises(ValueError, match="engine's configured model revision"):
        engine.generate(request)
    assert not native.queued


@pytest.mark.parametrize("engine_type,max_tokens", [
    (rollout.SymbolicRolloutEngine, 4096), (factorial.FactorialRolloutEngine, 8192),
])
def test_engine_rejects_an_adapter_trained_for_the_other_model(tmp_path, native, engine_type, max_tokens):
    model, adapter_model = "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"
    adapter = tmp_path / "wrong-adapter"
    hashes = write_adapter(adapter, adapter_model)
    engine = engine_type(model=model, revision=MODEL_REVISIONS[model])
    with pytest.raises(ValueError, match="pinned rank-128 model"):
        engine.generate(request_for(model, max_tokens, adapter, hashes))
    assert not native.queued


@pytest.mark.parametrize("model,revision", [
    ("Qwen/Qwen3-14B", "main"),
    ("Qwen/Qwen3-14B", MODEL_REVISIONS["Qwen/Qwen3-32B"]),
    ("Qwen/Qwen3-8B", "unsupported"),
    (None, None),
])
def test_unknown_or_mismatched_model_revision_is_rejected_before_loading(native, model, revision):
    with pytest.raises(ValueError, match="pinned revision"):
        rollout.validate_model_revision(model, revision)
    with pytest.raises(ValueError, match="pinned revision"):
        rollout.SymbolicRolloutEngine(model=model, revision=revision)
    assert not native.arguments


def test_default_engine_remains_pinned_to_32b(native):
    engine = rollout.SymbolicRolloutEngine()
    assert engine.model == rollout.MODEL == factorial.MODEL == "Qwen/Qwen3-32B"
    assert engine.revision == rollout.REVISION == factorial.REVISION == MODEL_REVISIONS[engine.model]
