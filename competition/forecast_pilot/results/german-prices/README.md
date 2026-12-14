# German day-ahead electricity prices

Untuned Qwen added **0.00%** to the two-slope Lasso when given the outage series directly. When allowed to choose a source, it chose the same series and raised mean squared error (MSE) by **1.28%**. Neither arm met the prespecified requirement of a 3% reduction in each half of 2017 and a positive lower bound on the combined gain. [Frozen protocol](protocol.txt) · [Scorecard](scorecard.json)

The later model comparison used the same six German feature prompts to test whether a different checkpoint could produce new predictors and reduce forecast error. [Gemma and Muse experiment](capacity/README.md)

## Forecast results

The target was the hourly German auction price for the next day. We kept the published LEAR ensemble prediction and fit a Lasso to its errors. Each competing method could use both German forecasts, outage activity, and ordinary transformations. The best control on 2016 validation used just Amprion's load forecast and the wind-plus-solar forecast across three transmission operators. We scored all 8,736 hours from January 2 through December 31, 2017. The score is the percentage reduction in MSE relative to that control. The interval resamples paired blocks of 28 whole days. [Benchmark and input definitions](https://arxiv.org/abs/2008.08004) · [Paired daily losses](choice-daily.csv.gz)

| Method | Pooled MSE (EUR/MWh)² | First 26 weeks | Last 26 weeks | Pooled MSE reduction vs control (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Published LEAR | 58.0354 | −7.74% | −19.59% | −13.38% [−17.76%, −8.54%] |
| Best control available to all arms | 51.1887 | Reference | Reference | Reference |
| Three classical proposals | 51.1887 | 0.00% | 0.00% | 0.00% [0.00%, 0.00%] |
| Qwen given outage activity | 51.1887 | 0.00% | 0.00% | 0.00% [0.00%, 0.00%] |
| Qwen choosing its source | 51.8459 | −1.18% | −1.40% | −1.28% [−1.80%, −0.44%] |

The ordinary correction lowered MSE by **11.80%** relative to published LEAR. The classical search and fixed-source Qwen both kept that correction. Source-choice Qwen improved mean absolute error by 0.05% against the control (95% interval −0.36% to +0.60%). Requiring exactly two nonzero coefficients gave the same MSE results. Removing the cap left less than 0.001% incremental MSE difference for either Qwen arm. [All fits, coefficients, losses and sensitivities](scorecard.json)

The published neural ensemble on the same 8,736 hours achieved MSE 46.6498, **8.87% lower** than our two-slope control (95% interval 0.07% to 17.78%). Its gains were 3.08% and 15.24% across the two folds. A different forecaster can improve on this control. Recovering that advantage with a few generated formulas remains an open question. The market and dates were already examined in the earlier benchmark search and count as development data. [Authors' forecast archive](https://github.com/jeslago/epftoolbox/blob/47d6e0629f65ebd19d3c12cb5689dbad0c2ea078/forecasts/Forecasts_DE_DNN_LEAR_ensembles.csv) · [Reference comparison and verification](verification.json)

## What Qwen generated

All six completions parsed. Five produced a varying series. Every varying proposal lay in the linear span of the ordinary inputs on the 2016 design data. The model generated four distinct expressions across the six calls. [Raw model turns and search responses](generations.json)

A follow-up compared the original fixed-source prompts with wording that asked Qwen to check units, variation and redundancy. Each version generated zero novel predictors in three attempts, and both selected the same two-slope forecast on the 2017 development data. One original response hit the job deadline. [Paired prompt results and replay](prompt-check/README.md)

| Prompt | Qwen given outage activity | Qwen choosing its source |
| --- | --- | --- |
| Scarcity | `abs(r + market − ext)` | `ext + (r − market)` |
| Ramps | `ext + r` | `ext + (r − market)` |
| Regime | `abs((r + market) − (r + market))` | `ext + (r − market)` |

Here `r` is regional load in MW, `market` is wind-plus-solar output forecast in MW across a different area, and `ext` is a count of outages. The source-choice expression adds one unit per outage to an arithmetic difference of two forecasts. It learned one coefficient for the whole expression. The fixed-source regime formula is identically zero. [Input cards](sources.json) · [2016 residual summaries given to Qwen](design-diagnostics.json)

The repeated expression illustrates a problem with rewarding importance alone. Removing it and refitting its particular set of predictors raised MSE, giving it a positive **1.70%** contribution (95% interval 0.48% to 2.62%, using the refitted subset as denominator). Yet the same expression lost to the best ordinary correction available with the same information. A reward based only on that removal test would have favored it. [Per-feature comparisons](scorecard.json)

## What was knowable before the auction

EEX's public notice viewer retains five years of revisions. We could not verify planned MW for 2016–17 delivery hours as known at the prior-day noon auction. The public research archive reconstructs which notices were active at each observation hour, and its cleaned capacity fields incorporate realized generation. We used the count of distinct active EEX notices at **10 a.m. Berlin time on the prior day**. It covers planned and unplanned outages and stays constant over the 24 delivery slots. Two implementations agreed on every one of the 728 daily counts. [EEX notice history](https://www.eex-transparency.com/power/de/umms) · [Fusar Bassini's archive and data attribution](https://zenodo.org/records/15204429) · [Reconstruction code](https://github.com/chiara-fb/avail-time-series/blob/main/iterate.py) · [Auction timing, p. 157](https://data.bundesnetzagentur.de/Bundesnetzagentur/SharedDocs/Downloads/EN/BNetzA/PressSection/ReportsPublications/2016/monitoringreport_2016.pdf#page=157)

Qwen issued a DataCite search for historical weather data and German price forecast errors. Its literal query returned zero records. A keyword retry returned four irrelevant records. Qwen then chose outages from the three options we had checked in advance, which also included the prior day's Nordic auction price and using only the German inputs. Open search contributed zero usable new sources in this run. [Exact query, search results, and choice](generations.json)

## Replay

The team froze the prompts, evaluator, source digests and selection rule in private commit `db198753` before Qwen ran. Halo loaded the pinned untuned Qwen checkpoint in FP32 on a Modal CPU. There were eight model calls, one for search, one for source choice and six for formulas. Personal Modal usage for this stage was $0.09249. Cumulative pilot usage reached $1.03228 of the $2 authorization. [Frozen requests](requests.json) · [Personal Modal charges](billing.json) · [Coding-agent traces](coding-trajectories.tar.gz)

From the checkout root, replay the archive locally with Python, NumPy, pandas, scikit-learn and PyArrow. The first command downloads the public snapshots and regenerates the 2016 prompts. The second scores the recorded Qwen responses without paid inference.

```bash
work=$(mktemp -d)
python -m competition.forecast_pilot.german_prices prepare --cache "$work/data" --output "$work/prompts"
python -m competition.forecast_pilot.german_prices score --cache "$work/data" --output "$work/scores"
```

Optimization warnings occurred at some penalty values in the original regression paths. Every selected capped fit converged. Raising the iteration limit tenfold kept both primary results identical. A second calculation from the saved daily losses reproduced all 934 checked values within 1.5 × 10⁻¹⁴. [Numerical checks](verification.json) · [Outage-source daily losses](fixed-daily.csv.gz)

The official Halo image passed lint and all 128 pilot tests. The broader repository convention suite timed out before its result arrived. Modal declined the recovery request at the personal workspace's spend limit. [Verification receipt](verification.json)
