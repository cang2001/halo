# Model size and formula constraints

The earlier Qwen experiment produced readable JSON in all eight first drafts. Nine of fourteen expressions failed. Eight of those nine named an unavailable input or operation, used the wrong number of arguments, or combined these errors. The remaining expression requested a one-session z-score, which has no usable standard deviation. A format constraint can prevent those mistakes. Whether a model can express a requested idea or invent a predictive feature are separate questions. [Archived formula audit](../validity/formula_audit.json) · [Selective repair results](../selective/README.md)

## Comparisons fixed before inference

The primary size comparison uses the original Qwen3 4B and 8B checkpoints with thinking disabled. A third checkpoint, Qwen3-4B-Instruct-2507, links these results to the previous pilot. Its instruction training differs. Each checkpoint gets the same eight prompts under two decoding modes, for 48 first attempts. Both modes request the same compact JSON expression. Ordinary greedy decoding can emit any token. Grammar-constrained greedy decoding restricts the next token to a continuation of a legal expression. This tests the decoding restriction while keeping the wording and mathematical language fixed. [Model revisions, assignments and prompts](requests.json) · [Original Qwen3 release](https://qwenlm.github.io/blog/qwen3/) · [July 4B model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

An expression can combine industry returns, market returns and the supplied VIX where available. Ten arithmetic and time-series operators, four window lengths and up to three nested operations per path allow new formulas. The model emits one feature with an 80-token ceiling and gets one attempt. Every call starts with a fresh context. The runner records input and output tokens, end-of-sequence status, model revision and actual hardware. It uses the same native bfloat16 CPU, Halo image and model loader throughout. [Frozen source snapshots](source_receipts.json)

## What the eight prompts measure

- Four translation prompts specify a feature in words. The scorer checks JSON and grammar, variation and coverage on synthetic inputs, and numerical agreement with the requested feature, including the pattern of missing observations. The three paths use independent random series, periodic shocks, and a copy of the random series with added gaps and flat stretches. A legal expression can implement the wrong formula. Scoring references stay outside the model messages.
- Four forecasting prompts ask for one original feature for the food-products or transportation portfolio, using returns alone or returns with a fixed VIX observation. Each prompt receives only historical model diagnostics through 2020. The two portfolios have not supplied prompts in the earlier pilots. Selecting VIX in advance holds source access fixed.
- Forecasts use the same starting Lasso, expanding validation folds, and common dates in 2021–2023. Report every assigned forecast's MSE and gain relative to its starting Lasso. An observed invalid proposal contributes the starting forecast. Missing calls remain identifiable. Compare the classical one-feature and full-dictionary controls, source usage and equivalent dictionary columns. Keep data from 2024 onward reserved.

The decoding comparisons pair ordinary and constrained answers to each prompt within a checkpoint. The size comparisons pair the two original checkpoints within each mode. Report whether a valid but incorrect translation becomes correct and whether a forecast improves against its own baseline. A gain in syntax alone supports a format explanation for execution. A consistent size difference in semantic accuracy under the same constraints would support a capability explanation. The four forecast assignments share two portfolios and the same historical period, so treat small MSE differences as descriptive. The July checkpoint, a change in forecasting inputs relative to prior experiments, and the absence of a rationale field limit comparisons to the earlier pilot.

## Replay

```bash
python -m competition.forecast_pilot.diagnostic_requests --cache /tmp/forecast-cache --output /tmp/format-size
modal run competition/forecast_pilot/modal_diagnostic.py --requests-path /tmp/format-size/requests.json --output-path /tmp/format-size/generations.json
python -m competition.forecast_pilot.diagnostic_scores --cache /tmp/forecast-cache --output /tmp/format-size
```

For a replay with the archived model calls, copy `requests.json`, `generations.json` and `source_receipts.json` into the output directory and execute the last command. The cumulative personal Modal pilot cap is $2.
