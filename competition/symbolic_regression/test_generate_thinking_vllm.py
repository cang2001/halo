"""Check frozen vLLM provenance, native token stops, and completion persistence on CPU."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from competition.symbolic_regression import generate_thinking_vllm as generation


class Tokenizer:
    eos_token_id = 2

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [99] if text == "</think>" else [8, 9]

    def decode(self, token_ids, *, skip_special_tokens):
        vocabulary = {2: "<eos>", 11: "intermediate", 99: "</think>", 101: "7"}
        return "".join(vocabulary[token] for token in token_ids if not skip_special_tokens or token != 2)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
        return messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"


def completion(tokens, finish="stop", stop=None, index=0):
    return SimpleNamespace(token_ids=tokens, finish_reason=finish, stop_reason=stop, index=index)


@pytest.mark.parametrize(
    "tokens,finish,closed,answer,count",
    [
        ([11, 99, 101, 2], "stop", True, "7", 1),
        ([11, 99, 101, 101], "length", True, "77", 1),
        ([11, 101, 2], "stop", False, "", 2),
        ([11, 11, 11, 11], "length", False, "", 4),
        ([99, 99, 101, 2], "stop", True, "</think>7", 0),
    ],
)
def test_native_tokens_preserve_thinking_and_finish_contract(tokens, finish, closed, answer, count):
    row = generation.completion_row(
        Tokenizer(), completion(tokens, finish), {"id": "q", "slug": "q"}, 2, 17, 99, {2}, 4
    )
    assert row["token_ids"] == tokens
    assert row["thinking_closed"] == closed
    assert row["final_answer"] == answer
    assert row["thinking_tokens"] == count
    assert row["finish_reason"] == ("eos" if finish == "stop" else "length")
    assert row["engine_finish_reason"] == finish


@pytest.mark.parametrize(
    "tokens,finish,stop",
    [
        ([11, 99, 101], "stop", None),
        ([11, 2, 101], "stop", None),
        ([11, 99, 101, 2], "length", None),
        ([11], "length", None),
        ([11, 99, 101, 2], "stop", "custom"),
        ([11, 99, 101, 2], "stop", 3),
        ([11], "abort", None),
    ],
)
def test_inconsistent_native_stops_fail_without_fabricating_eos(tokens, finish, stop):
    with pytest.raises(ValueError):
        generation.completion_row(
            Tokenizer(), completion(tokens, finish, stop), {"id": "q", "slug": "q"}, 2, 17, 99, {2, 3}, 4
        )


@pytest.fixture
def frozen(tmp_path):
    model = "Qwen/Qwen3-14B"
    revision = generation.MODEL_REVISIONS[model]
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"fake test weights")
    generation.atomic_json(
        adapter / "adapter_config.json",
        {
            "base_model_name_or_path": model,
            "revision": None,
            "r": 128,
            "peft_type": "LORA",
            "bias": "none",
        },
    )
    generation.atomic_json(
        adapter / "numeracy_provenance.json",
        {
            "model": model,
            "revision": revision,
            "files": {
                name: generation.file_sha256(adapter / name)
                for name in ("adapter_model.safetensors", "adapter_config.json")
            },
        },
    )
    payload = {
        "model": model,
        "revision": revision,
        "thinking": True,
        "engine": "vllm",
        "samples_per_task": 8,
        "generator_source_sha256": generation.file_sha256(generation.Path(generation.__file__)),
        "protocol": {
            "seed": 17,
            "gpu": "NVIDIA H200",
            "seed_strategy": generation.SEED_STRATEGY,
            "engine_config": generation.ENGINE_CONFIG,
            "sampling": {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 8192},
        },
        "tasks": [
            {"id": str(i), "slug": f"q{i}", "messages": [{"role": "user", "content": f"question {i}"}]}
            for i in range(2)
        ],
    }
    request_path = tmp_path / "requests.json"
    generation.atomic_json(request_path, payload)
    return model, revision, adapter, request_path, tmp_path / "generations.json", payload


@pytest.mark.parametrize("defect", ["weights", "revision", "config"])
def test_adapter_provenance_fails_closed(frozen, defect):
    model, revision, adapter, *_ = frozen
    if defect == "weights":
        (adapter / "adapter_model.safetensors").write_bytes(b"changed")
    elif defect == "revision":
        revision = "wrong"
    else:
        (adapter / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError):
        generation.verify_adapter(adapter, model, revision)


@pytest.mark.parametrize("defect", ["source", "engine", "sampling", "seed", "identity"])
def test_frozen_request_protocol_cannot_silently_change(frozen, defect):
    model, revision, _, _, _, payload = frozen
    sampling = payload["protocol"]["sampling"].copy()
    if defect == "source":
        payload["generator_source_sha256"] = "changed"
    elif defect == "engine":
        payload["engine"] = "hf"
    elif defect == "sampling":
        payload["protocol"]["sampling"]["top_k"] = 20
    elif defect == "seed":
        payload["protocol"]["seed_strategy"] = "legacy_batch_seed"
    else:
        payload["tasks"][1]["id"] = payload["tasks"][0]["id"]
    with pytest.raises(ValueError):
        generation.validate_requests(payload, model, revision, 8, 17, sampling)


@pytest.mark.parametrize("with_adapter", [True, False])
def test_end_to_end_queues_all_requests_and_persists_out_of_order_completions(
    frozen, monkeypatch, caplog, with_adapter
):
    model, revision, adapter, requests, output, payload = frozen
    if not with_adapter:
        adapter = None
        payload["model_variant"] = "original"
        generation.atomic_json(requests, payload)
    queued, partial_counts, supplied_arguments = [], [], []

    class Engine:
        def get_tokenizer(self):
            return Tokenizer()

        def add_request(self, request_id, prompt, params, **kwargs):
            queued.append((request_id, prompt, params, kwargs))

        def has_unfinished_requests(self):
            return len(partial_counts) < 2

        def step(self):
            current = json.loads(output.with_suffix(".partial.json").read_text())
            partial_counts.append(len(current["rows"]))
            index = 2 - len(partial_counts)
            return [
                SimpleNamespace(
                    request_id=str(index),
                    prompt_token_ids=[8, 9],
                    finished=True,
                    outputs=[completion([11, 99, 101, 2], index=i) for i in reversed(range(8))],
                )
            ]

    def engine_args(**kwargs):
        supplied_arguments.append(kwargs)
        return kwargs

    modules = {
        "vllm": SimpleNamespace(
            LLMEngine=SimpleNamespace(from_engine_args=lambda _: Engine()), SamplingParams=lambda **kwargs: kwargs
        ),
        "vllm.engine.arg_utils": SimpleNamespace(EngineArgs=engine_args),
        "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *args: args),
        "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="FINAL_ONLY")),
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
            GenerationConfig=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: SimpleNamespace(eos_token_id=[2])
            ),
        ),
        "torch": SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda _: "NVIDIA H200")),
    }
    monkeypatch.setattr(generation.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(generation.importlib.metadata, "version", lambda name: "0.32.0" if name == "vllm" else "test")
    generation.generate(requests, output, model, revision, adapter, seed=17)
    result = json.loads(output.read_text())
    assert result["completed"] is True
    assert partial_counts == [0, 8]
    assert [(row["id"], row["sample"]) for row in result["rows"]] == [(str(i), j) for i in range(2) for j in range(8)]
    assert [item[2]["seed"] for item in queued] == [17, 18]
    assert all(row["engine_sample_seed"] == row["seed"] + row["sample"] for row in result["rows"])
    assert all(item[2]["n"] == 8 and item[2]["top_k"] == -1 for item in queued)
    assert all(item[2]["min_p"] == 0 and item[2]["repetition_penalty"] == 1 for item in queued)
    assert all(item[2]["stop_token_ids"] == [2] and item[2]["ignore_eos"] is False for item in queued)
    assert supplied_arguments[0]["max_lora_rank"] == 128
    assert supplied_arguments[0]["max_num_seqs"] == 16
    assert supplied_arguments[0]["revision"] == supplied_arguments[0]["tokenizer_revision"] == revision
    assert supplied_arguments[0]["generation_config"] == "vllm"
    assert result["engine_details"]["adapter_compute_dtype"] == ("bfloat16" if with_adapter else None)
    assert result["sampling"] == payload["protocol"]["sampling"]
    assert (
        result["rendered_prompts_sha256"]
        == hashlib.sha256(output.with_suffix(".prompts.json").read_bytes()).hexdigest()
    )
    if with_adapter:
        assert result["adapter"]["verified_numeracy_provenance"]["record"]["revision"] == revision
        assert all(item[3]["lora_request"] == ("selected-numeracy", 1, str(adapter)) for item in queued)
        assert result["model_variant"] == "sft_adapter"
    else:
        assert result["adapter"] is None
        assert all(item[3]["lora_request"] is None for item in queued)
        assert result["model_variant"] == "original"
    assert "intermediate" not in caplog.text


@pytest.mark.parametrize("request_variant,with_adapter", [("original", True), ("sft_adapter", False)])
def test_original_and_adapter_requests_cannot_be_substituted(frozen, request_variant, with_adapter):
    model, revision, adapter, requests, output, payload = frozen
    payload["model_variant"] = request_variant
    generation.atomic_json(requests, payload)
    with pytest.raises(ValueError, match="model selection"):
        generation.generate(requests, output, model, revision, adapter if with_adapter else None, seed=17)
