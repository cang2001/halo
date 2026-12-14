# Feature design for one-month industry volatility

One feature designed by Codex lowered pooled mean squared error (MSE) by 17.44% against the features proposed by untuned Qwen3-4B-Instruct-2507. The 95% paired interval was 5.85% to 27.97%. Across six industry portfolios, the Lasso with the Codex feature had MSE 0.211266, compared with 0.255886 for Qwen and 0.257280 for the starting Lasso. Giving the Lasso log VIX and today's market return as separate columns came within 0.06% of the Codex design. [Frozen protocol](protocol.json) · [Scorecard](scorecard.json)

## What the models knew

After each close, the Lasso forecast the log of the mean squared industry return over the next 22 trading sessions. Its three starting predictors measured the same quantity over the last 1, 5 and 22 sessions. Each calculation adds `1e-12` before taking the log. Both designers could use the industry's daily return `r`, the equal-weight return `market` across the 49 French industry portfolios, and `ext`, the most recent Cboe VIX close strictly before the forecast day. Industry and market returns include today's close and use decimal units. VIX uses index points and could be up to seven calendar days old. The formulas use `logabs(x) = log(abs(x) + 1e-12)`. [Data sources and snapshot hashes](source_receipts.json) · [Exact prompts](requests.json)

Codex specified one primary formula for all six industries, `logabs(ext) - logabs(ext) * market`. A negative market return raises the previous log VIX in this formula, and a positive return lowers it. The formula's pre-2021 correlation with plain log VIX was 0.993. We froze this choice and both secondary formulas before scoring these forecasts. Codex already knew that VIX had improved forecasts for other industries during the same 2021–2023 period. The six Qwen prompts named VIX as an input and omitted those earlier results. The comparison therefore reflects both formula design and Codex's prior evidence about which input to use. [Protocol commit](https://github.com/cang2001/halo-private/commit/b34b982d6a33a5fb748492e6c35ea32ddfc68210) · [Earlier pilot](../capacity-format/README.md)

Qwen received one prompt per industry with the target, input units, observation times and starting features. Greedy decoding used the same depth-three expression grammar available to Codex. The prompts supplied neither examples nor model errors. Four replies used `logabs((r-market)*lag(r,22))`, and the steel and utilities replies used `logabs(mean(r-market,22))`. All six ended at the end-of-sequence token, varied on the numerical checks and entered their respective Lasso with a nonzero coefficient. Neither expression used VIX. Only the downstream Lassos were fit. Qwen kept its published instruction weights. [Raw completions and token IDs](generations.json)

## Results by industry

Each industry had a separate Lasso with training data starting in 2010. We fit medians and scales on the training rows, selected the penalty on forward validation in 2019 and 2020, and refit on targets observed by December 31, 2020. All methods forecast the same 731 dates, from January 4, 2021 to November 28, 2023. The final 22-session target ended on December 29, 2023. Pooled MSE gives each of the 4,386 industry-dates equal weight. The percentage reduction is `100 × (1 − MSE_candidate / MSE_comparator)`. [Dated squared errors](daily_squared_errors.csv.gz) · [Fit and split details](../../evaluation.py)

| Industry | Starting MSE | Qwen MSE | Codex MSE | Qwen vs starting | Codex vs starting | Codex vs Qwen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aerospace | 0.31680 | 0.31510 | 0.25501 | +0.54% | +19.51% | +19.07% |
| Chemicals | 0.23432 | 0.23418 | 0.17137 | +0.06% | +26.86% | +26.82% |
| Insurance | 0.24462 | 0.24368 | 0.23877 | +0.38% | +2.39% | +2.01% |
| Machinery | 0.20266 | 0.20269 | 0.13227 | −0.02% | +34.73% | +34.74% |
| Steel | 0.21684 | 0.21331 | 0.18201 | +1.63% | +16.06% | +14.68% |
| Utilities | 0.32845 | 0.32636 | 0.28818 | +0.64% | +12.26% | +11.70% |

The prespecified interval uses 10,000 paired circular block draws of 63 consecutive trading dates. Each draw keeps all six industries and both forecasts together. The primary contrast stayed positive with 22-session blocks (3.66% to 29.14%) and 126-session blocks (3.53% to 29.30%). The intervals describe variation across dates for these fixed forecasts on six industries new to the pilot. The evaluation excluded 2024 onward. The source archives are later snapshots and may contain historical revisions. [Bootstrap method](../../headroom_uncertainty.py)

## How much did the formula add to VIX?

Adding the VIX level to the starting Lasso reduced error by 17.11%, close to the primary formula's 17.88%. In insurance, the VIX level reduced error by 25.26%, while the formula reduced it by 2.39%. Every fit retained the three starting columns. The 34-column dictionary adds 31 fixed predictors derived from returns. These control comparisons are descriptive, with 63-session intervals and no adjustment for multiple comparisons. [All control fits and intervals](scorecard.json)

| Candidate | Comparator | Pooled MSE reduction | 95% interval |
| --- | --- | ---: | ---: |
| Primary formula | Starting Lasso | +17.88% | +6.06% to +28.59% |
| Qwen features | Starting Lasso | +0.54% | +0.01% to +1.00% |
| Primary formula | VIX level | +0.93% | −6.42% to +8.22% |
| Primary formula | Log VIX | +1.32% | +0.30% to +2.35% |
| Primary formula | 22-session market log realized variance | +17.00% | +6.04% to +27.15% |
| Primary formula | Log VIX and market return as separate columns | +0.06% | −0.82% to +1.20% |
| Primary formula | 34-column returns dictionary | +5.86% | −6.87% to +17.52% |
| Log VIX plus primary formula | Log VIX | +1.52% | +0.45% to +2.61% |
| Dictionary and log VIX plus primary formula | Dictionary and log VIX | −0.175% | −0.94% to +0.58% |
| `ext * (std(r,22) / std(market,22))` | Starting Lasso | +1.50% | −5.67% to +8.85% |
| `logabs(std(r-market,22))` | Starting Lasso | +0.12% | −5.37% to +4.34% |

![Pooled error reduction and 95% paired intervals for the primary formula against Qwen and five classical controls.](comparisons.png)

The interval for Qwen's gain against the starting Lasso included zero at both sensitivity block lengths. The primary formula retained a nonzero coefficient in every industry, yet adding it to the dictionary and log VIX slightly increased pooled error. A reward for active features alone would credit both designers in all six industries despite their different forecast errors. Whether post-training can teach a model to recover these gains on fresh tasks remains open.

## Replay

The six recorded generations used FP32 on a CPU in the official `hopper-1.3.0` Halo image. Three earlier CPU allocations failed the native BF16 check before loading weights. The FP32 client recorded a deadline after all six replies had been saved, so its trace retains the status `interrupted`. The score includes each saved reply once. An independent resampling of the archived daily losses reproduced all 12 contrasts at all three block lengths, with a maximum absolute difference of `7.63e-16` in interval endpoints. [FP32 trace](generations.json) · [BF16 preflights](bf16-preflights.json) · [Verification](verification.json) · [Billing](billing.json) · [Coding trajectories](coding-trajectories.tar.gz)

From the checkout root, these commands replay the archived model replies and plot the results. Set `FORECAST_CACHE` to the directory containing the original `sources/` cache. With an empty cache, scoring fetches the public inputs and checks the effective data hashes against the frozen receipts.

```bash
records=competition/forecast_pilot/results/designed-features
work=$(mktemp -d)
python -m competition.forecast_pilot.headroom \
  --cache "${FORECAST_CACHE:-$work/cache}" --records "$records" \
  --trace "$records/generations.json" --output "$work/scores"
MPLBACKEND=Agg python "$records/plot_comparisons.py" \
  "$work/scores/scorecard.json" "$work/comparisons.png"
```
