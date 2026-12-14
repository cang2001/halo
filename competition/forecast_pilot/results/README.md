# Untuned Qwen forecasting pilot

Qwen selected a usable external series in all four lookup attempts. Neither the raw-data arm nor the external-data arm produced an executable feature set. All eight proposals therefore received the starting Lasso’s forecast. A separate source-only check found that the VIX level improved the Banks forecast while the crude-oil volatility index (OVX) worsened the Oil forecast.

## Development forecasts

The entries below are mean squared errors for five-session log realized variance. Lower is better. Each column uses the same 748 forecast dates from January 4, 2021 through December 21, 2023. The compact controls and Lasso regularization were selected using earlier data. [Baselines and validation scores](baselines.json) · [All eight proposals and controls](scorecard.json)

| Inputs added to the three-column Lasso | Oil MSE | Banks MSE |
| --- | ---: | ---: |
| None | 0.57961 | 0.80800 |
| Qwen formulas using returns, two attempts per industry | 0.57961 | 0.80800 |
| Qwen formulas with access to Cboe, two attempts per industry | 0.57961 | 0.80800 |
| One classical feature, selected from two proposals | 0.57849 | 0.81377 |
| Two classical features, selected from two proposals | 0.60390 | 0.71928 |
| Full classical dictionary, 34 total columns | 0.67921 | 0.71526 |
| Level of the index Qwen selected | 0.61716 | 0.65659 |
| Index level and its five-session change | 0.61716 | 0.65659 |

Both seeds chose OVX for Oil and VIX for Banks from nine daily series on Cboe’s historical-data page. We extended the source-only check to invalid formulas after inspecting response syntax and before scoring. Adding VIX directly reduced Banks development MSE by 18.74%. Adding OVX directly increased Oil MSE by 6.48%, despite a 6.22% reduction in earlier validation MSE. Lasso assigned zero weight to the five-session change in both development fits. [Source choices and model responses](generations.json) · [Publisher URLs and input digests](source_receipts.json)

## Why the formulas failed

One Oil response reached its 512-token limit inside a JSON string. The other seven responses parsed as JSON and each called the unsupported function `log`. Inspecting all 13 formulas in those responses showed nine referring to unavailable inputs and four computing a one-session z-score. These counts overlap. A one-session z-score has a zero denominator on every forecast date. None of the 13 qualified individually under the frozen rules. [Original prompts](requests.json) · [Original outputs](generations.json)

For example, one Banks response proposed `log(1 + lag(VIX,1))`. Its rationale linked market volatility to bank risk. The prompt supplied the series as `ext` and exposed `logabs`. We showed baseline feature names in the diagnostics and gave no worked example. Several responses reused those names as inputs. One Oil response subtracted the same expression from itself. These failures measure how the untuned model handled this particular interface. [Formula grammar](../sources.py) · [Run protocol](../README.md)

## Reward and model conditioning

All three importance penalties selected the starting model in all four industry/arm combinations. With no valid candidate there is no empirical basis here for choosing a penalty. The joint drop-all importance in the proposed reward equals the relative MSE gain when both use the same refitted baseline and split. Increasing its weight then only rescales gain. The scorer also measures the change in error when each feature is removed and the Lasso is refit.

With five-day market log variance and 22-day industry downside log variance added to the starting Lasso, MSE was 0.59682 for Oil and 0.78537 for Banks. No generated formulas qualified for replay against this expanded baseline. The model received only the original starting context. The 34-column dictionary was built for this pilot. The teammate’s dictionary and candidate archive were unavailable.

## Verification and cost

A fresh source checkout in Halo 1.3.0 reproduced every proposal outcome and control. The largest absolute numerical difference across the scorecard and baselines was below `2e-15`. Ruff and all 22 pilot tests passed, including 15 additional subtests. The broader Halo CPU convention suite had 23 failures and 19 setup errors. All 42 cases also failed on the unchanged Halo base in the same runner. Modal’s ephemeral port range starts below Halo’s test port pool, and the runner lacks `/proc/self/clear_refs`. [Verification record](verification.json)

Modal reported about $0.19 against the $2 pilot cap, including CPU inference, checks, and network usage. All pilot apps stopped. The inference trace contains each prompt, response, seed and output token ID. The coding archive contains the visible project records from four Codex sessions after redaction and secret scanning. [Billing record](billing.json) · [Inference trace](generations.json) · [Coding sessions](coding-trajectories.tar.gz)

## Next experiment

We ran the first comparison below on electronic equipment and retail. [Paired formula results](validity/README.md)

1. On fresh development industries, compare this prompt with a typed formula representation that defines the inputs and allowed operations explicitly. Include an executable example, keep the model free to compose new expressions and supply a validation error for one repair attempt. Give both arms the same number of model calls and total tokens. Measure first-attempt and final validity separately, and have a human compare each expression with its rationale before seeing forecast scores.
2. When both arms yield usable proposals, cross the original and expanded starting feature sets. Generate once per starting set and score each proposal on both. Compare publisher-catalog lookup with open-web source discovery at the same query budget. Require a publisher URL, observation and release dates, and a cached snapshot. Score the selected series level under the same availability rules as each generated transformation.
3. Select the importance penalty on training and development tasks spanning several industries, regimes, targets and horizons. Use blocked time splits, reserve entire task groups, and keep overlapping five-day target windows out of adjacent partitions. Compare the untuned model and a Halo-trained adapter only after freezing the data, reward and evaluator.

The pilot used an untuned checkpoint in the official Halo image on Modal CPU. Modal declined H100 access before allocating a GPU. This is a retrospective experiment with historical data downloaded in 2026 and a model released after the development period. The 2024-and-later observations remain reserved for evaluation. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Run and replay instructions](../README.md)
