"""Verify frozen thinking prompts, token boundaries, coverage and comparison provenance."""

import json

import pytest

from competition.symbolic_regression import thinking_evaluate as evaluation
from competition.symbolic_regression.numeracy_data import MODEL, MODEL_REVISION


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def sha(path):
    return evaluation.digest(path.read_bytes())


@pytest.fixture
def records(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest, examples = {"splits": {}}, []
    for split, count in (("validation", 128), ("test", 256), ("test_longer", 128)):
        rows = [
            {
                "id": f"{split}-{index}",
                "split": split,
                "domain": ("Integer", "Float", "ScientificNotation")[index % 3],
                "task": "multiply_hard" if split == "test_longer" and index < 32 else "add",
                "difficulty": "length-7",
                "answer": "2",
                "prompt": [
                    {"role": "system", "content": "Return exactly one number."},
                    {"role": "user", "content": f"Question {split}-{index}: compute 1 times 2."},
                ],
            }
            for index in range(count)
        ]
        path = dataset / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["splits"][split] = {"file": path.name, "sha256": sha(path), "rows": count}
        examples.extend(rows)
    write_json(dataset / "manifest.json", manifest)
    reference_requests = tmp_path / "reference-requests.json"
    write_json(
        reference_requests,
        {
            "model": MODEL,
            "revision": MODEL_REVISION,
            "dataset_manifest_sha256": sha(dataset / "manifest.json"),
            "tasks": [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in examples],
        },
    )
    source = tmp_path / "generator.py"
    source.write_text("# Fixed test generator source\n")
    requests = tmp_path / "requests.json"
    evaluation.prepare(dataset, reference_requests, source, requests)
    request = json.loads(requests.read_text())
    prompts = tmp_path / "generations.prompts.json"
    write_json(
        prompts,
        [
            {
                "id": row["id"],
                "slug": row["slug"],
                "messages_sha256": evaluation.messages_digest(row["messages"]),
                "prompt": "".join(
                    f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in row["messages"]
                )
                + "<|im_start|>assistant\n",
                "input_tokens": 17,
            }
            for row in request["tasks"]
        ],
    )
    adapter = {
        "files_sha256": {"adapter_config.json": "config-fixture", "adapter_model.safetensors": "weights-fixture"}
    }
    generated = {
        "model": MODEL,
        "revision": MODEL_REVISION,
        "request_sha256": sha(requests),
        "samples_per_task": 8,
        "thinking": True,
        "generator_source_sha256": sha(source),
        "rendered_prompts_sha256": sha(prompts),
        "eos_token_ids": [99],
        "thinking_end_token_id": 98,
        "adapter": adapter,
        **request["protocol"],
        "rows": [],
    }
    for index, task in enumerate(request["tasks"]):
        for sample in range(8):
            generated["rows"].append(
                {
                    "id": task["id"],
                    "slug": task["id"],
                    "sample": sample,
                    "completion": "synthetic scratch 999 </think>2",
                    "final_answer": "2",
                    "thinking_closed": True,
                    "thinking_tokens": 1,
                    "token_ids": [10, 98, 20, 99],
                    "completion_tokens": 4,
                    "input_tokens": 17,
                    "finish_reason": "eos",
                    "seed": generated["seed"] + (index // 2) * 2,
                }
            )
    generations = tmp_path / "generations.json"
    write_json(generations, generated)
    previous_generations = tmp_path / "previous-generations.json"
    previous_protocol = {
        "model": MODEL,
        "revision": MODEL_REVISION,
        "thinking": False,
        "sampling": {**generated["sampling"], "batch_size": 8, "max_new_tokens": 128},
        "seed": generated["seed"],
        "gpu": "NVIDIA H100 80GB HBM3",
    }
    write_json(previous_generations, previous_protocol)
    previous_score = tmp_path / "previous-score.json"
    write_json(
        previous_score,
        {
            **previous_protocol,
            "dataset_manifest_sha256": request["dataset_manifest_sha256"],
            "generations_sha256": sha(previous_generations),
            "adapter": adapter,
            "samples_per_question": 8,
            "groups": [
                {
                    **{key: row[key] for key in ("id", "split", "domain", "task", "answer")},
                    "samples": [
                        {"sample": sample, "completion": "0", "correct": False, "truncated": False}
                        for sample in range(8)
                    ],
                }
                for row in examples
            ],
        },
    )
    return {
        "dataset": dataset,
        "requests": requests,
        "reference_requests": reference_requests,
        "generations": generations,
        "rendered_prompts": prompts,
        "reference_score": previous_score,
        "reference_generations": previous_generations,
        "output": tmp_path / "report",
    }


def test_frozen_subset_and_successful_comparison(records):
    request = json.loads(records["requests"].read_text())
    assert len(request["tasks"]) == 32
    assert [task["id"] for task in request["tasks"]] == [f"test_longer-{index}" for index in range(32)]
    assert all(set(task) == {"id", "slug", "messages"} for task in request["tasks"])
    result = evaluation.score(**records)
    assert result["metrics"]["accuracy"] == 1
    assert result["metrics"]["completions"] == 256
    assert result["metrics"]["thinking_tokens"]["mean"] == 1
    comparison = json.loads((records["output"] / "comparison.json").read_text())
    assert comparison["metrics"]["all"]["before_accuracy"] == 0
    assert comparison["metrics"]["all"]["accuracy_delta"] == 1
    assert comparison["before_protocol"]["sampling"]["max_new_tokens"] == 128
    assert comparison["after_protocol"]["sampling"]["max_new_tokens"] == 8192
    assert "not a pure" in comparison["interpretation"]
    assert "synthetic scratch" not in (records["output"] / "summary.json").read_text()
    assert "synthetic scratch" in (records["output"] / "answers.json").read_text()
    with pytest.raises(FileExistsError):
        evaluation.score(**records)


def test_saved_qwen_thinking_sidecar_style_has_no_prefilled_think_tag(records):
    requests = json.loads(records["requests"].read_text())
    generated = json.loads(records["generations"].read_text())
    prompts = json.loads(records["rendered_prompts"].read_text())
    assert all(prompt["prompt"].endswith("<|im_end|>\n<|im_start|>assistant\n") for prompt in prompts)
    assert all("<think>" not in prompt["prompt"] for prompt in prompts)
    assert evaluation.verify_rendered_prompts(requests, generated, records["rendered_prompts"]) == {
        task["id"]: 17 for task in requests["tasks"]
    }


@pytest.mark.parametrize(
    "suffix",
    [
        "<|im_start|>assistant\n<think>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\n",
        "<|im_start|>assistant",
    ],
)
def test_non_native_or_thinking_off_prompt_suffix_is_rejected(records, suffix):
    prompts = json.loads(records["rendered_prompts"].read_text())
    prompts[0]["prompt"] = prompts[0]["prompt"].removesuffix("<|im_start|>assistant\n") + suffix
    write_json(records["rendered_prompts"], prompts)
    generated = json.loads(records["generations"].read_text())
    generated["rendered_prompts_sha256"] = sha(records["rendered_prompts"])
    write_json(records["generations"], generated)
    with pytest.raises(ValueError, match="native Qwen"):
        evaluation.score(**records)


@pytest.mark.parametrize(
    "case", ["wrong_numeric_suffix", "reasoning_contains_gold", "boxed_final", "no_close", "truncated_after_close"]
)
def test_only_closed_untruncated_exact_final_answer_can_score(records, case):
    payload = json.loads(records["generations"].read_text())
    row = payload["rows"][0]
    if case == "wrong_numeric_suffix":
        row["final_answer"] = "2.0000000000000000001"
    elif case == "reasoning_contains_gold":
        row.update(completion="synthetic scratch 2 </think>3", final_answer="3")
    elif case == "boxed_final":
        row["final_answer"] = "\\boxed{2}"
    elif case == "no_close":
        row.update(
            token_ids=[10, 20, 99], completion_tokens=3, thinking_tokens=2, thinking_closed=False, final_answer=""
        )
    else:
        row.update(token_ids=[10, 98, 20], completion_tokens=3, finish_reason="length")
    write_json(records["generations"], payload)
    result = evaluation.score(**records)
    assert result["metrics"]["correct"] == 255
    answers = json.loads((records["output"] / "answers.json").read_text())["rows"]
    assert not answers[0]["correct"]


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "duplicate",
        "wrong_index",
        "bool_index",
        "thinking_false",
        "request_hash",
        "source_hash",
        "prompt_hash",
        "model",
        "seed",
        "token_close",
        "token_count",
        "eos",
        "input_count",
        "protocol",
    ],
)
def test_malformed_generation_or_provenance_is_rejected(records, defect):
    payload = json.loads(records["generations"].read_text())
    row = payload["rows"][0]
    if defect == "missing":
        payload["rows"].pop()
    elif defect == "duplicate":
        payload["rows"].append(row.copy())
    elif defect == "wrong_index":
        row["sample"] = 8
    elif defect == "bool_index":
        row["sample"] = False
    elif defect == "thinking_false":
        payload["thinking"] = False
    elif defect in {"request_hash", "source_hash", "prompt_hash"}:
        payload[
            {
                "request_hash": "request_sha256",
                "source_hash": "generator_source_sha256",
                "prompt_hash": "rendered_prompts_sha256",
            }[defect]
        ] = "changed"
    elif defect == "model":
        payload["model"] = "wrong"
    elif defect == "seed":
        row["seed"] += 1
    elif defect == "token_close":
        row["thinking_closed"] = False
    elif defect == "token_count":
        row["thinking_tokens"] += 1
    elif defect == "eos":
        row["finish_reason"] = "length"
    elif defect == "input_count":
        row["input_tokens"] += 1
    else:
        payload["sampling"]["batch_size"] = 8
    write_json(records["generations"], payload)
    with pytest.raises(ValueError):
        evaluation.score(**records)
    assert not records["output"].exists()


@pytest.mark.parametrize(
    "defect",
    [
        "reordered_requests",
        "changed_messages",
        "wrong_render_source",
        "previous_adapter",
        "previous_score_hash",
        "previous_thinking",
    ],
)
def test_frozen_prompts_and_previous_selected_model_are_verified(records, defect):
    if defect in {"reordered_requests", "changed_messages"}:
        payload = json.loads(records["requests"].read_text())
        if defect == "reordered_requests":
            payload["tasks"].reverse()
        else:
            payload["tasks"][0]["messages"][0]["content"] = "changed"
        write_json(records["requests"], payload)
        generated = json.loads(records["generations"].read_text())
        generated["request_sha256"] = sha(records["requests"])
        write_json(records["generations"], generated)
    elif defect == "wrong_render_source":
        prompts = json.loads(records["rendered_prompts"].read_text())
        prompts[0]["messages_sha256"] = "changed"
        write_json(records["rendered_prompts"], prompts)
        generated = json.loads(records["generations"].read_text())
        generated["rendered_prompts_sha256"] = sha(records["rendered_prompts"])
        write_json(records["generations"], generated)
    elif defect == "previous_thinking":
        previous = json.loads(records["reference_generations"].read_text())
        previous["thinking"] = True
        write_json(records["reference_generations"], previous)
        score = json.loads(records["reference_score"].read_text())
        score["generations_sha256"] = sha(records["reference_generations"])
        write_json(records["reference_score"], score)
    else:
        score = json.loads(records["reference_score"].read_text())
        if defect == "previous_adapter":
            score["adapter"]["files_sha256"]["adapter_model.safetensors"] = "changed"
        else:
            score["generations_sha256"] = "changed"
        write_json(records["reference_score"], score)
    with pytest.raises(ValueError):
        evaluation.score(**records)


def test_32b_preparation_changes_only_pinned_model_identity(records, tmp_path):
    output = tmp_path / "32b-requests.json"
    evaluation.prepare(
        records["dataset"], records["reference_requests"], tmp_path / "generator.py", output, model="Qwen/Qwen3-32B"
    )
    original = json.loads(records["requests"].read_text())
    changed = json.loads(output.read_text())
    assert changed == {**original, "model": "Qwen/Qwen3-32B", "revision": evaluation.MODEL_REVISIONS["Qwen/Qwen3-32B"]}


@pytest.fixture
def vllm_records(records, tmp_path):
    original_bytes = records["requests"].read_bytes()
    requests = tmp_path / "requests-vllm.json"
    evaluation.prepare(
        records["dataset"], records["reference_requests"], tmp_path / "generator.py", requests, engine="vllm"
    )
    assert records["requests"].read_bytes() == original_bytes
    request = json.loads(requests.read_text())
    generated = json.loads(records["generations"].read_text())
    generated.update(engine="vllm", request_sha256=sha(requests), **request["protocol"])
    generated["engine_details"] = {
        "version": "0.32.0",
        "sampling_top_k": -1,
        "arguments": {"enable_lora": True},
        "token_ids_include_eos": True,
        "child_seed_strategy": "task_seed_plus_sample_index",
    }
    indices = {task["id"]: index for index, task in enumerate(request["tasks"])}
    for row in generated["rows"]:
        row.update(seed=generated["seed"] + indices[row["id"]], engine_finish_reason="stop", engine_stop_reason=99)
    write_json(records["generations"], generated)
    records["requests"] = requests
    return records


@pytest.mark.parametrize("native_stop_reason", [None, 99])
def test_vllm_native_eos_and_task_seeds_are_scored_without_relabeling(vllm_records, native_stop_reason):
    generated = json.loads(vllm_records["generations"].read_text())
    generated["rows"][0]["engine_stop_reason"] = native_stop_reason
    write_json(vllm_records["generations"], generated)
    result = evaluation.score(**vllm_records)
    assert result["engine"] == "vllm"
    assert result["seed_strategy"] == "seed_plus_task_index"
    assert result["engine_config"] == {"max_num_seqs": 16}
    assert "batch_size" not in result["sampling"]
    assert result["metrics"]["correct"] == 256
    comparison = json.loads((vllm_records["output"] / "comparison.json").read_text())
    assert comparison["before_protocol"]["engine"] == "hf"
    assert comparison["after_protocol"]["engine"] == "vllm"
    assert comparison["before_protocol"]["seed_strategy"] != comparison["after_protocol"]["seed_strategy"]


@pytest.mark.parametrize(
    "defect",
    [
        "missing_engine",
        "wrong_engine_config",
        "wrong_seed_strategy",
        "hf_batch_seed",
        "native_finish",
        "native_stop_token",
        "native_stop_string",
        "eos_omitted",
    ],
)
def test_vllm_engine_seeding_and_native_stop_evidence_are_required(vllm_records, defect):
    generated = json.loads(vllm_records["generations"].read_text())
    row = generated["rows"][8]
    if defect == "missing_engine":
        del generated["engine"]
    elif defect == "wrong_engine_config":
        generated["engine_config"]["max_num_seqs"] = 32
    elif defect == "wrong_seed_strategy":
        generated["seed_strategy"] = "seed_plus_batch_start_index"
    elif defect == "hf_batch_seed":
        row["seed"] = generated["seed"]
    elif defect == "native_finish":
        row["engine_finish_reason"] = "length"
    elif defect == "native_stop_token":
        row["engine_stop_reason"] = 100
    elif defect == "native_stop_string":
        row["engine_stop_reason"] = "arbitrary custom stop"
    else:
        row["token_ids"].pop()
        row["completion_tokens"] -= 1
    write_json(vllm_records["generations"], generated)
    with pytest.raises(ValueError):
        evaluation.score(**vllm_records)
    assert not vllm_records["output"].exists()


def test_vllm_length_termination_is_incorrect_even_with_numeric_final_answer(vllm_records):
    generated = json.loads(vllm_records["generations"].read_text())
    row = generated["rows"][0]
    row.update(
        token_ids=[10, 98, 20],
        completion_tokens=3,
        finish_reason="length",
        engine_finish_reason="length",
        engine_stop_reason=None,
    )
    write_json(vllm_records["generations"], generated)
    result = evaluation.score(**vllm_records)
    assert result["metrics"]["correct"] == 255
    assert result["metrics"]["truncations"] == 1


@pytest.mark.parametrize(
    "answer,within",
    [("2.02", True), ("1.98", True), ("2.0200000000000000001", False), ("1.9799999999999999999", False)],
)
def test_one_percent_threshold_uses_exact_arithmetic(vllm_records, answer, within):
    generated = json.loads(vllm_records["generations"].read_text())
    generated["rows"][0]["final_answer"] = answer
    write_json(vllm_records["generations"], generated)
    read_args = {
        key: vllm_records[key]
        for key in ("dataset", "requests", "reference_requests", "generations", "rendered_prompts")
    }
    result = evaluation.read_evaluation(**read_args)
    assert not result["rows"][0]["correct"]
    assert result["rows"][0]["within_one_percent"] is within


@pytest.fixture
def matched_records(vllm_records, tmp_path):
    sft_requests = tmp_path / "sft-requests.json"
    sft_generations = tmp_path / "sft-generations.json"
    sft_requests.write_bytes(vllm_records["requests"].read_bytes())
    sft_generations.write_bytes(vllm_records["generations"].read_bytes())
    original_requests = tmp_path / "original-requests.json"
    evaluation.prepare(
        vllm_records["dataset"],
        vllm_records["reference_requests"],
        tmp_path / "generator.py",
        original_requests,
        engine="vllm",
        model_variant="original",
    )
    original = json.loads(vllm_records["generations"].read_text())
    original.update(adapter=None, model_variant="original", request_sha256=sha(original_requests))
    original["rows"][0]["final_answer"] = "2.02"
    write_json(vllm_records["generations"], original)
    return {
        **{
            key: vllm_records[key]
            for key in ("dataset", "reference_requests", "generations", "rendered_prompts", "output")
        },
        "requests": original_requests,
        "sft_requests": sft_requests,
        "sft_generations": sft_generations,
        "sft_rendered_prompts": vllm_records["rendered_prompts"],
    }


def test_matched_original_and_sft_thinking_report_preserves_previous_artifacts(matched_records):
    before = matched_records["sft_generations"].read_bytes()
    result = evaluation.score_original(**matched_records)
    assert result["model_variant"] == "original"
    assert result["adapter"] is None
    assert result["metrics"]["correct"] == 255
    assert result["metrics"]["within_one_percent"] == 256
    assert matched_records["sft_generations"].read_bytes() == before
    comparison = json.loads((matched_records["output"] / "comparison.json").read_text())
    assert comparison["metrics"]["all"]["accuracy_delta_sft_minus_original"] == 1 / 256
    assert comparison["metrics"]["all"]["within_one_percent_delta_sft_minus_original"] == 0
    assert (matched_records["output"] / "complete.json").exists()
    with pytest.raises(FileExistsError):
        evaluation.score_original(**matched_records)


@pytest.mark.parametrize("defect", ["adapter_on_original", "sft_without_adapter", "engine_arguments", "packages"])
def test_original_sft_variant_or_protocol_mismatch_is_rejected(matched_records, defect):
    path = matched_records["generations"] if defect == "adapter_on_original" else matched_records["sft_generations"]
    data = json.loads(path.read_text())
    if defect == "adapter_on_original":
        data["adapter"] = {"files_sha256": {"adapter_model.safetensors": "wrong"}}
    elif defect == "sft_without_adapter":
        data["adapter"] = None
    elif defect == "engine_arguments":
        data["engine_details"]["arguments"]["enable_lora"] = False
    else:
        data["packages"] = {"vllm": "changed"}
    write_json(path, data)
    with pytest.raises(ValueError):
        evaluation.score_original(**matched_records)
    assert not matched_records["output"].exists()
