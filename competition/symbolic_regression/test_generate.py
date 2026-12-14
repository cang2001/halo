"""Exercise thinking extraction and the unchanged legacy sampling path without a GPU."""

import hashlib
import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from competition.symbolic_regression import generate as generation


class FakeInputs(dict):
    def to(self, device):
        assert device == "cuda"
        return self


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.template_calls = []

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [99] if text == "</think>" else [8, 9]

    def decode(self, token_ids, *, skip_special_tokens):
        vocabulary = {0: "<pad>", 2: "<eos>", 11: "intermediate", 99: "</think>", 101: "7", 102: "0", 103: "0"}
        return "".join(vocabulary[token] for token in token_ids if not skip_special_tokens or token not in {0, 2})

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return "thinking prompt" if kwargs["enable_thinking"] else "legacy prompt"

    def __call__(self, prompts, **kwargs):
        assert kwargs == {"add_special_tokens": False, "padding": True, "return_tensors": "pt"}
        return FakeInputs(input_ids=torch.tensor([[8, 9]] * len(prompts)))


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([11, 99, 101, 2], {"final_answer": "7", "thinking_tokens": 1, "thinking_closed": True}),
        ([11, 99, 101], {"final_answer": "7", "thinking_tokens": 1, "thinking_closed": True}),
        ([11, 101, 2], {"final_answer": "", "thinking_tokens": 2, "thinking_closed": False}),
        ([11, 101], {"final_answer": "", "thinking_tokens": 2, "thinking_closed": False}),
        ([99, 2], {"final_answer": "", "thinking_tokens": 0, "thinking_closed": True}),
        ([11, 99, 99, 101, 2], {"final_answer": "</think>7", "thinking_tokens": 1, "thinking_closed": True}),
        ([], {"final_answer": "", "thinking_tokens": 0, "thinking_closed": False}),
    ],
)
def test_split_only_after_first_verified_close(tokens, expected):
    assert generation.split_thinking(FakeTokenizer(), tokens, 99, {2}) == expected


@pytest.mark.parametrize("tokens,decoded", [([98, 99], "</think>"), ([], ""), ([99], "<unk>")])
def test_thinking_requires_a_verified_single_token(tokens, decoded):
    tokenizer = Mock()
    tokenizer.encode.return_value = tokens
    tokenizer.decode.return_value = decoded
    with pytest.raises(ValueError, match="single </think> token"):
        generation.thinking_end_token(tokenizer)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    tokenizer = FakeTokenizer()
    model = Mock()
    model.generation_config = SimpleNamespace(eos_token_id=2)
    model.generate.return_value = torch.tensor([[8, 9, 11, 99, 101, 2, 0], [8, 9, 11, 99, 101, 102, 103]])
    monkeypatch.setattr(generation.AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    monkeypatch.setattr(generation.AutoModelForCausalLM, "from_pretrained", Mock(return_value=model))
    monkeypatch.setattr(generation, "configure_float32_matmul_precision", Mock())
    monkeypatch.setattr(generation, "finalize_loaded_model", Mock())
    monkeypatch.setattr(generation.torch.cuda, "get_device_name", lambda _: "CPU-test")
    monkeypatch.setattr(generation.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(generation.importlib.metadata, "version", lambda _: "test")
    task = {"id": "one", "slug": "one", "messages": [{"role": "user", "content": "3 + 4"}]}
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps({"tasks": [task]}))
    return tokenizer, model, task, requests, tmp_path / "generations.json"


def test_thinking_propagates_template_and_records_eos_and_length_separately(runtime, caplog):
    tokenizer, model, task, requests, output = runtime
    with caplog.at_level(logging.INFO, logger=generation.__name__):
        generation.generate(
            requests,
            output,
            "Qwen/Qwen3-14B",
            "pinned",
            2,
            20261212,
            thinking=True,
            max_new_tokens=8192,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
        )
    result = json.loads(output.read_text())
    assert tokenizer.template_calls == [
        (task["messages"], {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True})
    ]
    assert result["thinking"] is True
    assert result["thinking_end_token_id"] == 99
    assert result["eos_token_ids"] == [2]
    assert (
        result["generator_source_sha256"]
        == hashlib.sha256(generation.Path(generation.__file__).read_bytes()).hexdigest()
    )
    prompts_path = output.with_suffix(".prompts.json")
    assert result["rendered_prompts_sha256"] == hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    prompt = json.loads(prompts_path.read_text())[0]
    assert prompt["id"] == task["id"]
    assert (
        prompt["messages_sha256"]
        == hashlib.sha256(
            json.dumps(task["messages"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
    )
    eos_row, length_row = result["rows"]
    assert eos_row["completion"] == "intermediate</think>7"
    assert eos_row["final_answer"] == "7"
    assert eos_row["token_ids"] == [11, 99, 101, 2]
    assert eos_row["finish_reason"] == "eos"
    assert length_row["final_answer"] == "700"
    assert length_row["finish_reason"] == "length"
    assert length_row["thinking_closed"] is True
    assert length_row["completion_tokens"] == 5
    assert "intermediate" not in caplog.text
    kwargs = model.generate.call_args.kwargs
    assert {
        key: kwargs[key] for key in ("num_return_sequences", "max_new_tokens", "temperature", "top_p", "top_k")
    } == {"num_return_sequences": 2, "max_new_tokens": 8192, "temperature": 1.0, "top_p": 1.0, "top_k": 0}


def test_default_preserves_legacy_prompt_and_row_schema(runtime):
    tokenizer, _, task, requests, output = runtime
    generation.generate(requests, output, "Qwen/Qwen3-14B", "pinned", 2, 20261212)
    result = json.loads(output.read_text())
    assert tokenizer.template_calls == [
        (task["messages"], {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False})
    ]
    assert result["thinking"] is False
    assert (
        not {"generator_source_sha256", "rendered_prompts_sha256", "thinking_end_token_id", "eos_token_ids"}
        & result.keys()
    )
    assert json.loads(output.with_suffix(".prompts.json").read_text()) == [
        {"slug": "one", "prompt": "legacy prompt", "input_tokens": 2}
    ]
    assert result["rows"][0] == {
        "slug": "one",
        "id": "one",
        "sample": 0,
        "completion": "intermediate</think>7",
        "token_ids": [11, 99, 101, 2],
        "finish_reason": "eos",
        "completion_tokens": 4,
        "input_tokens": 2,
        "seed": 20261212,
    }
