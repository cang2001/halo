# Repairing individual formulas

We compare two repair prompts on the eight first drafts from the [paired formula experiment](../validity/README.md). That run covered electronic equipment and retail with and without a Cboe series, using infix and typed JSON formulas. Five of the fourteen initial formulas passed the synthetic probe, and nine failed. None of the eight complete drafts passed. The first drafts and earlier development scores were known when we designed this follow-up.

## What Qwen receives

The eight new calls replay the original first-turn messages and first assistant replies, including the same catalog lookup result where applicable. Qwen receives the slot number and validator feedback for each invalid expression. It returns a list of replacement expressions keyed by slot. A valid slot stays fixed. Every name and rationale stays attached to its original slot, including when Qwen repairs its expression. The model sees only the original task evidence and synthetic validation feedback.

The checkpoint, Halo image, native bfloat16 precision, sampling settings, repair seed and 512-output-token ceiling match the old repair calls. Each first draft gets one new repair call. The frozen control consists of the eight recorded whole-proposal repair replies. Reusing the two source calls and eight first drafts makes the comparison paired. The change includes more specific error messages and an output schema for replacements.

The evaluator applies a unique, well-formed replacement to its requested slot if it passes the original probe. It rejects duplicate edits to a slot and records attempts to edit a locked or nonexistent slot. An unsuccessful edit leaves that invalid slot unresolved. Other eligible replacements and already valid formulas keep their positions. The selection uses synthetic inputs and never receives forecast scores.

## Outcomes

1. Count resolved sets under the original all-formulas-valid rule, by format and across the eight assignments. Report how many of the nine invalid first-draft formulas were repaired and verify that the five locked rows retained their original contents.
2. Report performance when all usable formulas survive even if a sibling still fails. Compare with using only the five initially valid formulas before any repair. Also compare with retaining individually valid formulas in the previous whole-proposal replies. This separates the effect of keeping usable rows from the effect of asking Qwen to fix an expression.
3. Score all eight assignments with the same Lasso, public source snapshots and 748 development forecast dates in 2021–2023. Report MSE and relative change against the starting Lasso and the previous repair results. Apply the previous historical coverage, near-duplicate and refit-ablation checks. An invalid or empty completed proposal receives the starting forecast. A missing model call is reported separately. Keep 2024 onward reserved.

Generate the anonymous formula-and-rationale packet before reading the new forecast scores. This small, retrospective comparison supports paired observations on these drafts. Testing performance on new tasks and selecting a training reward remain separate experiments.

## Reproduce

From the repository root, the following commands create the eight requests, run inference and score the results. Use the archived public data cache or download the same observations through the scorer. The generation call uses one personal Modal CPU with native bfloat16, zero automatic retries, a 13-minute execution limit and a 15-minute caller deadline. A host without the required instructions exits before fetching any weights. The original cumulative Modal pilot cap is $2.

```bash
python -m competition.forecast_pilot.selective prepare --output /tmp/selective-run
FORECAST_PILOT_DEVICE=cpu FORECAST_PILOT_REQUIRE_BF16=1 modal run competition/forecast_pilot/modal_generate.py --requests-path /tmp/selective-run/requests.json --output-path /tmp/selective-run/generations.json
python -m competition.forecast_pilot.selective blind --output /tmp/selective-run
python -m competition.forecast_pilot.selective score --output /tmp/selective-run --cache /tmp/forecast-cache
```

To replay an archived run without model calls, copy its requests, generations and source receipts into a new output directory and run the last two commands there.
