# German price feature prompts

Neither version of the prompt produced a novel predictor in three attempts with untuned Qwen3-4B. All five completed formulas varied across the 8,712 design hours in 2016, but a linear combination of the 15 existing predictors reproduced each one. Giving Lasso the generated formulas yielded a 0.00% reduction in mean squared error (MSE) on the German 2017 development data. [Formula audit](audit.json) · [Forecast scorecard](development/scorecard.json)

| Prompt | Original wording | Revised wording |
| --- | --- | --- |
| Scarcity | `abs(r+market-ext)` | `ext+r` |
| Ramps | `ext+r` | `ext+ext` |
| Regime | Job deadline cut off the expression | `ext+r` |

`r` is the regional load forecast in MW, `market` is forecast wind and solar generation in MW, and `ext` is the prior-day outage count. The count stays fixed across the day's 24 delivery hours. The revised ramp formula doubled the count. The other two revised formulas were identical and tracked load with an absolute correlation above 0.9999. The original scarcity formula stayed on the positive side of the absolute value throughout 2016. [Recorded model responses](generations.json) · [Independent numerical check](independent-2016.json)

## Paired experiment

Each pair received the same outage source, 2016 error summaries and formula grammar. The revised prompt also asked Qwen to choose an hourly price mechanism, check units, simplify its expression and imagine two hours when the result would differ. Halo ran the same pinned `Qwen/Qwen3-4B-Instruct-2507` checkpoint in FP32 on a CPU with greedy decoding and an 80-token limit. [Frozen prompts](requests.json) · [Model and sampling settings](independent-2016.json)

The first job reached its wall-clock limit partway through the original regime response. We kept that attempt and used a second job for the one prompt still outstanding. Two of three original attempts and all three revised attempts compiled. Only two pairs finished on both sides, so this comparison cannot establish that the wording improved compilation. In an earlier run the complete original regime formula evaluated to zero on every design hour. [First job](evidence/cold/generations.json) · [Second job](evidence/suffix/generations.json) · [Earlier formula audit](replay.json)

A novel feature had to vary and have finite values on at least 100 hours and 90% of design hours. The standardized error from reconstructing it with the controls and earlier admitted features had to exceed 1e-8. An absolute correlation of 0.9999 or higher with a control or an earlier varying proposal in the same arm also excluded it. An assistant-designed control, `ext*(market-lag(market,2))`, passed on 8,710 finite hours. It was absent from the prompts and excluded from the forecast comparison. [Screening code](../../../german_prompt_check.py) · [Thresholds and projection](../../../german_evaluation.py)

## Forecast result and cost

Both arms selected the same two-coefficient Lasso on 2016 validation. It used the load and renewable generation forecasts and dropped every Qwen feature. On the 8,736 previously examined hours in 2017, both arms and the same-source control had MSE 51.1887 (EUR/MWh)² and mean absolute error 4.1709 EUR/MWh. Their predictions were identical in both halves of the year. [Development scorecard](development/scorecard.json) · [Independent replay from daily losses](development/verification.json)

The shared Modal workspace `pilanci-78609` posted $0.08515841 for the two inference jobs and the image checks. Combined with $1.03228154 in earlier personal workspace charges, the pilot used $1.11743995 of its $2 cap. Lint and all 131 pilot tests passed in the official Halo image. The broader suite recorded 23 failures and 19 errors involving the container's ephemeral port range and a missing procfs entry. The same 42 checks failed or errored on the unmodified competition base. [Modal charges](billing.json) · [Image checks and base comparison](image-checks.json)

## Replay

Run these commands from the checkout root to screen the recorded responses and reproduce the development scores.

```bash
work=$(mktemp -d)
records=competition/forecast_pilot/results/german-prices/prompt-check
python -m competition.forecast_pilot.german_prompt_check audit --cache "$work/data" --records "$records" --output "$work/audit.json"
python -m competition.forecast_pilot.german_prompt_check development --cache "$work/data" --records "$records" --output "$work/development"
```
