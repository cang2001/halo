# Model-generated features for German electricity prices

We asked untuned models to write one formula each for scarcity, ramps and price regimes under two prompt wordings. Each model saw the same inputs available before the auction, including an external outage count. A formula counted as novel when its 2016 values added variation outside the existing predictors and earlier proposals under the same wording. Forecast performance was measured separately, after Lasso selected a configuration on 2016 validation. [Frozen protocol](protocol.md) · [Exact prompts](requests.json)

**Neither Gemma 4 26B-A4B nor Muse Glimmer 30B beat the same-source Lasso control.** Gemma produced four numerically novel proposals across the two wordings. Muse produced two distinct formulas across its six responses, both linear combinations of inputs already available to Lasso. [Combined scorecard](scorecard.json)

## Gemma 4 26B-A4B

All six Gemma formulas compiled on the first attempt. Three of the original proposals and one of the revised proposals passed the novelty screen. The original wording raised 2017 forecast MSE by 1.29%. With the revised wording, validation selected the ordinary two-coefficient correction and reproduced the control predictions exactly. The control had MSE 51.1887 (EUR/MWh)² across 8,736 hours. These dates had already been used for development. [Model responses](evidence/initial/generations.json) · [Fits and losses](gemma26b/development.json)

| Prompt wording | Compiled | Admitted as novel | MSE reduction, first half | MSE reduction, second half | Pooled MSE reduction (95% paired interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 3/3 | 3/3 | −1.18% | −1.40% | −1.29% [−1.80%, −0.44%] |
| Revised | 3/3 | 1/3 | 0.00% | 0.00% | 0.00% [0.00%, 0.00%] |

The formulas show where a reward for novelty alone could mislead training. Two original proposals varied with load and renewable generation, yet their outage terms simplified to a constant or to zero. The selected scarcity formula, `r-market+ext/logabs(ext)`, had a relative projection error of only 2.77 × 10⁻⁷ against the 15 design predictors. Under the revised wording, the ramp proposal multiplied by `abs(ext-ext)`, and the regime proposal repeated the scarcity proposal. [Worker outputs](evidence/initial/worker-events.jsonl) · [Novelty rule](../../../german_prompt_check.py)

The scarcity formula lowered validation MSE from 51.536 to 51.401 in 2016. A training reward based on that split would favor the formula. In 2017, its MSE was 51.847 against 51.189 for the control. [Per-method selection scores](gemma26b/development.json)

## Muse Glimmer 30B

All six Muse formulas compiled on their first attempt. With the original wording, Muse proposed `r+ext` for scarcity and `r+market` for both ramps and regimes. With the revised wording it proposed `r+ext` three times. The 15 existing design predictors could reproduce every formula. Both arms selected the ordinary Lasso correction and matched its forecast at every hour, with 0.00% MSE improvement in each half of 2017. Here `r` means regional load, `market` means wind and solar generation, and `ext` is the outage count. [Native responses](evidence/muse/generations.json) · [Forecast scores](muse30b/development.json)

The earlier Qwen3-4B CPU experiment also admitted zero novel formulas. Gemma and Muse both ran in BF16 on an 80 GB H100. The previous Qwen experiment used FP32 on a CPU and one generation reached its time limit. The five-model plan also lists July Qwen3-4B, Gemma 4 E4B and July Qwen3-30B-A3B. Their H100 prompts were unstarted. [Earlier Qwen results](../prompt-check/README.md) · [Assignment and receipt counts](scorecard.json)

## Reproduction

The private branch recorded the prompts and model revisions in `0446f340` before generation. The H100 workers ran the inference code from `7f22c28d` in the official Halo Hopper image. Muse used a temporary Modal volume holding the nine files from its pinned public revision. A separate replay checked all 12 input and output token sequences, the 2016 novelty decisions and 108 forecast gains and interval bounds. The maximum numerical difference was 1.21 × 10⁻¹⁵. [Weights and checksums](evidence/staging/public-manifest.json) · [Independent verification](verification.json)

Run the scorer from the repository root. It downloads the public forecast inputs on the first invocation and reuses the recorded model responses.

```bash
records=competition/forecast_pilot/results/german-prices/capacity
work=$(mktemp -d)
python -m competition.forecast_pilot.german_capacity \
  --requests "$records/requests.json" \
  --receipt "$records/evidence/initial/generations.json" \
  --receipt "$records/evidence/muse/generations.json" \
  --cache "$work/data" --output "$work/scores"
```

All 152 pilot tests and repository lint passed in the official image. The broader convention suite reported 24 failures and 19 errors. Every one reproduced on the unmodified competition base in the same image. [Image checks](image-checks.json) · [Coding-agent traces](../coding-trajectories.tar.gz)

The comparison ran in the shared Modal workspace `pilanci-78609`. Its posted charges came to $0.78154, including checkpoint transfer and image verification. Cumulative pilot charges reached $1.89898 of the $2 authorization. [Itemized pilot charges](billing.json)
