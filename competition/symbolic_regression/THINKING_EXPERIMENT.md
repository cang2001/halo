# Longer-number multiplication with thinking

This is a new inference experiment on the selected SFT adapters. It does not train models or replace previous results. Requests contain the original messages for exactly 32 `test_longer/multiply_hard` questions, in their original 512-question evaluation order; gold answers stay in the local dataset. Qwen3-14B and Qwen3-32B retain their pinned revisions.

Prepare each model's requests after the generator source is finalized:

```sh
python -m competition.symbolic_regression.thinking_evaluate prepare \
  --dataset DATASET --reference-requests ORIGINAL_512_REQUESTS \
  --generator-source competition/symbolic_regression/generate.py \
  --model Qwen/Qwen3-14B --output NEW_THINKING_REQUESTS
```

The default `--engine hf` retains the original thinking-request schema and uses Hugging Face generation with batch size 2. A distinct `--engine vllm` profile uses continuous batching with `max_num_seqs=16`, and seeds each question with `20261212 + task_index`; it does not report a fictitious fixed batch size. Its new requests must pin `competition/symbolic_regression/generate_thinking_vllm.py` as `--generator-source`, and use a new path such as `requests-vllm.json`. Original HF requests and partial results are preserved.

Both thinking profiles freeze eight samples per question, temperature 1, top-p 1, logical top-k 0, maximum 8192 new tokens, and H200. vLLM maps logical top-k 0 to its native disabled value, -1. The previous no-thinking evaluation used the HF engine, maximum 128 new tokens, batch size 8 and H100. The generated question subset, engine and seed strategy can also change the random-number sequence. Report this as a descriptive comparison on matched questions, not a pure causal effect of switching thinking on.

For the vLLM profile, add `--engine vllm` and the separate generator source to `prepare`. Scoring infers the engine only from the frozen request, rejects mismatched generation metadata, and records both engines and seed strategies in the comparison. HF legacy artifacts without an engine field retain the HF interpretation. No artifacts are silently relabeled as vLLM.

Score only after all 256 responses are present:

```sh
python -m competition.symbolic_regression.thinking_evaluate score \
  --dataset DATASET --reference-requests ORIGINAL_512_REQUESTS \
  --requests NEW_THINKING_REQUESTS --generations NEW_GENERATIONS \
  --rendered-prompts NEW_GENERATIONS_PROMPTS \
  --reference-score PREVIOUS_SELECTED_MODEL_SFT_SCORE \
  --reference-generations PREVIOUS_SELECTED_MODEL_GENERATIONS \
  --output NEW_REPORT_DIRECTORY
```

The scorer verifies source/request/rendered-prompt hashes, model and adapter identity, complete sample coverage, and token IDs for the first thinking-close marker and EOS. Native Qwen thinking prompts end with `<|im_start|>assistant\n`; the prompt does not prefill `<think>`. The scorer requires that native suffix and rejects the empty thinking region inserted by the thinking-off template. vLLM records must also retain the native finish and stop reasons: `stop` must agree with an actual terminal EOS, while `length` cannot earn credit. No synthetic EOS tokens are appended. Only the complete final-answer suffix is parsed as one bounded decimal/scientific number and compared exactly with the gold value. It never extracts numbers from reasoning. Truncation, missing close markers and invalid final answers receive zero credit and are counted separately.

`summary.json` contains aggregate and per-domain accuracy and reasoning-length diagnostics. `comparison.json` and `comparison.csv` retain before/after protocols and question-level comparisons. `answers.json` preserves raw completions and final answers for audit; the CLI prints only numeric summaries, never reasoning text. Existing report paths are refused rather than overwritten.

## Original-model baselines with thinking on

Use `prepare --engine vllm --model-variant original` and omit `--adapter` when launching the generator. Requests explicitly distinguish original models from selected SFT adapters; either substitution is rejected. The prior SFT generator source is archived before adding this optional-adapter support. Original requests and outputs use a separate experiment directory.

`score-original` compares these original-model outputs with completed SFT thinking-on outputs. It takes the same dataset/request/generation arguments plus `--sft-requests`, `--sft-generations` and `--sft-rendered-prompts`, instead of the historical thinking-off score. It requires identical ordered questions, rendered prompts, pinned base, engine settings, package versions, sampling, task seeds and GPU type. The SFT outputs are regraded without modifying their original artifacts.

Both exact accuracy and relative error ≤1% require closed thinking and EOS. The 1% condition is evaluated as `100 * abs(prediction - target) <= abs(target)` with exact rational arithmetic; a zero target requires exact zero. Reports retain counts, truncation diagnostics, per-domain results and paired question counts. `complete.json` is written after all report files. This comparison keeps thinking enabled in both conditions and does not reuse the earlier thinking-off scores as a baseline.
