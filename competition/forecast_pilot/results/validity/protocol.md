# Can a formula example and one correction produce usable Lasso features?

In the [first experiment](../README.md), all eight proposed feature sets failed. We chose two fresh development industries, electronic equipment (Chips) and retail (Rtail), before generating the next proposals. The task is to forecast the log mean squared return over the next five sessions using observations available at the market close. The model receives a description of the starting Lasso and its 2019–2020 forecast errors.

## Paired comparisons

| Input access | Chips seed | Rtail seed |
| --- | ---: | ---: |
| Industry and market returns | 31 | 47 |
| Returns plus one series chosen from the Cboe catalog | 47 | 31 |

Within each of these four pairs, the same untuned Qwen checkpoint proposes one or two features twice. One prompt uses the original infix notation. The other teaches a nested JSON representation, lists the input symbols and gives a working example. Both can compose new formulas. Each web pair shares one model call to select a source from nine publisher records. This holds the selected evidence fixed across formats and tests discovery within one catalog.

Each proposal gets two formula calls with a limit of 512 output tokens each. The initial seed is in the table. The second seed is one greater. A deterministic check on synthetic inputs returns the first validation error. A failed proposal gets one attempt to correct it. A passing proposal is frozen and receives an acknowledgment request. A malformed acknowledgment leaves the accepted formula in place. The two source calls get up to 48 output tokens each. Sampling uses temperature 0.7, top-p 0.9 and top-k 20. The trace records actual input and output lengths.

## Outcomes

The primary comparison is the number of four assigned sets per format that pass on the first call and after the second call. Report both synthetic-probe validity and historical design-data validity. A usable historical feature needs at least 100 finite training-period observations and two distinct values. Report how many initially invalid sets recover, how many final sets use the external series and how many calls are missing. Freeze the actions and output before computing development metrics.

For each completed proposal, report the starting and augmented Lasso MSE and relative reduction on the same 2021–2023 dates. Invalid sets receive the starting forecast. Report infrastructure failures separately from the observed denominators. Compare the selected series level, its five-session change at a two-feature budget, the one- and two-feature classical controls, and the rebuilt 34-column dictionary. An external observation must precede the forecast date. Purge targets that mature across a split. Reserve 2024 onward.

For each usable feature, refit the model without it on the historical validation folds. Flag contributions at or below 0.001 of baseline validation MSE and near-duplicate columns. Replay the frozen sets with five-session market log variance and 22-session industry downside log variance added to the starting model. This measures the incremental value of the same formulas as the starting columns change. Separate generations conditioned on each starting model require another experiment.

Prepare a review packet with the industry, source when used, canonical formula, name and rationale before looking at forecast scores. A reviewer assesses agreement between each rationale and its formula without seeing scores or prompt format. Keep ratings separate from the numerical inclusion rule. Report any outstanding human review.

With four paired observations this experiment describes failure modes and development gains. The prompt representation changes along with its instructions and worked example. Training a Halo adapter, evaluating an importance weight across diverse tasks, and testing unrestricted web discovery require further runs.

## Running the experiment

Use the same Python dependencies and frozen public-data cache as the [first experiment](../../README.md). Save outputs outside the checkout. Generation uses the Halo model loader inside the official Hopper 1.3.0 image. The CPU run allows one container for up to 30 execution minutes and 32 minutes from submission. The cumulative personal Modal limit is $2.

```bash
python -m competition.forecast_pilot.validity prepare --cache /tmp/forecast-cache --output /tmp/validity
FORECAST_PILOT_DEVICE=cpu modal run competition/forecast_pilot/modal_generate.py --requests-path /tmp/validity/requests.json --output-path /tmp/validity/generations.json
python -m competition.forecast_pilot.validity blind --output /tmp/validity
python -m competition.forecast_pilot.validity score --cache /tmp/forecast-cache --output /tmp/validity
```

To replay without model calls, copy the frozen requests, generations and source receipts into a fresh output directory and run the last two commands there. Use the recorded input snapshots if a publisher has revised a historical series.

## Hardware decision during generation

The first allocation used float32. Its first draft took 218 seconds for 227 output tokens. At that rate the eight first drafts from the preceding pilot would take over 40 minutes, before the repair calls. We made the following decision using runtime and before development scoring.

Save the partial float32 trace with its missing calls. Run all eight frozen requests together on one CPU with native bfloat16, the precision used in the preceding pilot. A host lacking that capability exits before downloading weights or generating a response. Allow up to three such allocations, a maximum of 25 execution minutes for the replacement, and retain the cumulative spending limit. Stop the slower allocation when a compatible replacement starts, or after 12 minutes of generation, whichever comes first. Report both cohorts. No proposal from one allocation fills a missing cell in another.

Set `FORECAST_PILOT_REQUIRE_BF16=1` alongside `FORECAST_PILOT_DEVICE=cpu` in the generation command to reproduce the hardware choice for the completed run.

For an offline forecast replay from the repository root, use a cache with the recorded source snapshots. For the interrupted attempt, use the generations and receipts in `float32/` with the same parent requests file.

```bash
mkdir -p /tmp/validity-replay
cp competition/forecast_pilot/results/validity/{requests,generations,source_receipts}.json /tmp/validity-replay/
python -m competition.forecast_pilot.validity score --cache /tmp/forecast-cache --output /tmp/validity-replay
```
