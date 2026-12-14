# Feature selection and kernel construction for Beijing PM2.5

Qwen's constructed features reduced test MSE by 1.47% against the 44-column raw Lasso. A classical search that selected three features from the catalog reduced MSE by 1.52%. Giving Lasso the entire 24-feature catalog reduced MSE by 2.20%. The test covered 918 observed station-days across Aotizhongxin, Changping and Dingling from March 2016 through February 2017. [Frozen fit before the test](https://github.com/cang2001/halo-private/commit/9c894c604be598bf35d1d0bce9fa76c816dcd914) · [Test scores and uncertainty](scorecard.json)

## Forecast error

Qwen made five proposals per arm, with three feature slots per proposal. Two chronological validation folds selected the proposals and penalties. The table reports test MSE in (µg/m³)². Positive gains mean lower error than raw Lasso. [Protocol](protocol.md) · [Validation choices](validation.json) · [Station-day predictions](predictions.csv.gz)

| Method | Additional features | Test MSE | Gain vs raw |
|---|---:|---:|---:|
| Yesterday's observed peak | — | 6,917.58 | −142.76% |
| Raw Lasso | 0 | 2,849.59 | 0.00% |
| Qwen selection, strict scoring | 0 after fallback | 2,849.59 | 0.00% |
| Qwen selection, recoverable IDs | 3 | 2,831.17 | +0.65% |
| Best of five uniform catalog draws on validation | 3 | 2,814.04 | +1.25% |
| Qwen construction | 3 | 2,807.56 | +1.47% |
| Greedy selection, 69 sets evaluated | 3 | 2,806.23 | +1.52% |
| Full catalog | 24 | 2,786.81 | +2.20% |
| Full catalog plus Qwen's new kernels | 26 | 2,787.64 | +2.17% |
| Prespecified Codex design | 3 | 2,839.68 | +0.35% |

Every selector reply named real catalog IDs but duplicated each ID where the grammar expected a reference operator. The strict selector therefore fell back to raw Lasso. The constructor beat this fallback at all three stations. The paired 95% interval for its 1.47% gain was 0.13% to 3.25%. The point estimate missed the planned 2% threshold. We recovered literal catalog choices as an exploratory control after seeing the syntax error and before scoring the test. Against the recovered selector, the constructor gained 0.83% (−0.71% to +2.39%). Against greedy selection it lost 0.05% (−1.25% to +1.26%). Intervals resample 14-day blocks with all three stations together. Each interval covers one comparison. [Original ten replies](forecast-prefix.json) · [Recovery rule](protocol.md#exploratory-recovery-of-literal-catalog-ids)

Four of the five construction attempts compiled and improved on raw Lasso. Two returned identical programs, leaving three distinct valid designs. The rejected proposal used the 60th percentile as a landmark. The language supports the 25th, 50th and 75th percentiles. The largest reduction over all five attempts was 1.49%. None halved MSE. [Every attempted design and test score](scorecard.json)

## What the kernels contributed

The winning proposal multiplied two RBF similarities. One compared mean and late-evening PM2.5, and the other compared wind speed and late-evening PM2.5. Both used the same training-day landmark. It also added a wider RBF around a high-pollution landmark and the catalog's existing interaction between PM2.5 and the temperature–dew-point gap. Greedy selection independently chose a wind/PM similarity, that same interaction and a high-pollution RBF. [Exact winning expressions](validation.json)

Removing Qwen's two kernels raised MSE from 2,807.56 to 2,829.38. The corresponding gain from including them was 0.77% (−0.40% to +2.06%). Their columns had some variation outside the linear span of the raw predictors and full catalog. Across stations, 4.6% to 21.3% of the product kernel's centered training variation and 1.2% to 2.0% of the wider RBF's variation survived that projection. [Training projections](validation.json)

With the full catalog present, Lasso set the wider RBF coefficient to zero at all three stations. Only Changping retained the product kernel. Adding both kernels to the full catalog increased test MSE by 0.03% (gain interval −0.33% to +0.32%). This task provides evidence that Qwen can write usable kernels. It gives little evidence that the new kernels improve on feature selection. [Ablations](scorecard.json) · [Frozen coefficients](fit.json.gz)

## Translating specified features

Qwen received three ordered feature specifications per arm. It wrote each triple twice with the same seed, once as a bare array and once inside a versioned JSON document. The construction instructions specified exact signed filter weights, kernel coordinates, bandwidths, compositions and landmark percentiles. This test held the intended features fixed. Each row below covers three answers. [Frozen instructions and expected programs](requests.json) · [Strict format audit](format-audit.json)

| Arm and requested format | Valid JSON | Right outer shape | Executable under arm rules | Exact requested program | Same ordered features if explicit formulas allowed |
|---|---:|---:|---:|---:|---:|
| Selection, bare array | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Selection, versioned document | 3/3 | 3/3 | 0/3 | 0/3 | 3/3 |
| Construction, bare array | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Construction, versioned document | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 |

The versioned document fixed the outer shape on all six answers. In every versioned selection answer, Qwen expanded the correct three catalog entries in the requested order. The reference-only parser rejected all three. The last table column comes from an exploratory rereading of unedited, well-formed replies under the construction grammar. It gives credit for writing an equivalent expanded expression. [Expanded-meaning audit with examples](expanded-meanings.json)

The versioned construction answers failed inside the formulas. In one, Qwen placed a separate landmark on each branch and emitted the product as a top-level feature. The requested product had one shared landmark. Another answer omitted the landmark on a sum. The third omitted the coordinate-list wrapper around a wind filter. Qwen could invent an executable kernel in four of five open-ended forecasts, yet none of the three specified composite programs compiled in the versioned format. These three paired instructions measure a narrow skill and use ordinary sampling. [Unedited answers](generations.json)

## Forecast, model and output format

At the end of each local day, the forecast is the largest six-hour mean PM2.5 concentration during the following day. The study uses the first three Beijing stations alphabetically. The raw Lasso has 44 columns per station, covering prior pollution and weather at four lags plus weekly and annual seasonality. Each arm sees those fields, the same 24-entry catalog, and residual summaries from an earlier year. No new data source was retrieved by Qwen in this comparison. The archive lacks release and revision timestamps, so the forecast assumes that the previous day's measurements have arrived. [Task card](task_card.json) · [Chen (2017), UCI, CC BY 4.0](https://doi.org/10.24432/C5RK5G)

A kernel column is the similarity between a forecast row and one observed training row. The model can choose an RBF or Laplace kernel on up to three signals per component, a bandwidth, and a training landmark at the 25th, 50th or 75th percentile of the first signal. It can also add or multiply two kernels, which share a landmark. A signal can include a signed one- to seven-day finite impulse response filter or nested arithmetic. The evaluator fits medians, scales and landmarks on past rows. External series can be inputs in another task once they have been aligned to their availability dates. [Kernel implementation](../../kernel_features.py) · [Frozen catalog](catalog.json)

The untuned Qwen3-4B-Instruct-2507 ran locally on CPU in Q4_K_M with llama.cpp build 13056. Each arm had five seeds, a 320-token output cap per proposal, and three feature slots. We used ordinary sampling at temperature 0.7, top-p 0.9 and top-k 20. The quantizer identifies Qwen's checkpoint by Hub ID, without giving the upstream commit used for conversion. The derivative's own revision and weights SHA-256 are pinned. [Frozen prompts](requests.json) · [Quantized checkpoint](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/tree/ae44f08e1392f39c0e474af10c3ff8355c8b6688)

Qwen's upstream tokenizer reproduced all 22 prompt renderings, 22,725 input tokens, 1,648 output tokens and terminal stop tokens. All 22 calls reached end of sequence. An independent calculation checked every observed target against the hourly source and reproduced all ten paired comparisons from the saved forecasts. [Raw generation trace](generations.json) · [Tokenizer replay](tokenizer-check.json) · [Independent score verification](independent-replay.json)

A clean checkout reproduced the fitted models, validation choices, forecasts and scores byte for byte. The official Halo Hopper 1.3.0 image refit all models on a local CPU and chose the same penalties and winners. The largest MSE difference was 2.73 × 10⁻¹². Ruff and all 195 forecasting tests passed in that image. The broader framework suite had one GPT-OSS routing failure, which also failed on the unmodified competition base. [Replay and test receipts](replay-checks.json) · [Earlier clean-base reproduction](../belgian-prices/replay-checks.json) · [Competition coding trajectories](coding-trajectories.tar.gz)

## Replay

From the checkout root, these CPU commands rebuild the validation choices, fitted models and test scores from the recorded proposals. The first run downloads the public archive into the external cache. The second command can also use the committed fit directly by omitting `--lock`. This pilot incurred $0 in Modal and White Circle charges.

```bash
python -m competition.forecast_pilot.air_kernel_study design \
  --cache /tmp/beijing-data --output /tmp/beijing-design
python -m competition.forecast_pilot.air_kernel_study score \
  --cache /tmp/beijing-data --lock /tmp/beijing-design/fit.json.gz --output /tmp/beijing-score
```

To sample the frozen requests again, supply the pinned GGUF and the local llama.cpp `llama-server` executable. The recorded trace can also be audited without loading the model.

```bash
study=competition/forecast_pilot/results/beijing-kernels
python -m competition.forecast_pilot.kernel_generation generate \
  --requests "$study/requests.json" --model "$QWEN_GGUF" --runtime "$LLAMA_SERVER" \
  --output /tmp/beijing-new-generations.json
python -m competition.forecast_pilot.kernel_generation audit \
  --requests "$study/requests.json" --generations "$study/generations.json" \
  --output /tmp/beijing-format.json
python -m competition.forecast_pilot.kernel_generation format-meanings \
  --requests "$study/requests.json" --generations "$study/generations.json" \
  --strict-audit /tmp/beijing-format.json --output /tmp/beijing-meanings.json
```
