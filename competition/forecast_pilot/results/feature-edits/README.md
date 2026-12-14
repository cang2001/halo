# Can Qwen improve Lasso by omitting or transforming raw inputs?

On a fresh one-hour-ahead Seoul bike-demand forecast, three Codex-designed transformations lowered raw-Lasso test MSE by **18.64%** when Lasso could also use their original inputs. Replacing the originals lowered MSE by **16.87%**. The two fits used exactly the same three formulas. With a richer starting model, dropping the date trend improved the point estimate by **2.43%** beyond adding the same formulas, with a 95% interval of **−1.86% to +6.85%**. Untuned Qwen produced no executable Seoul edit plan. [Frozen protocol](protocol.md) · [Seoul dataset](https://doi.org/10.24432/C5F62R)

## Seoul results

The test covers 2,184 consecutive hours from September through November 2018. Lower MSE is better. Each column below has its own validation-selected Lasso penalty. The restored-input fit keeps the selected plan's exact formulas and all original predictors. The removal-only fit omits the original columns and their automatic representations without adding the formulas.

| Starting design and proposer | Baseline MSE | Edit MSE | Restore inputs MSE | Remove only MSE | Gain from removal, versus restoring inputs (95% CI) |
|---|---:|---:|---:|---:|---:|
| Raw, Qwen | 43,125 | 43,125 | 43,125 | 43,125 | 0%, identical predictions |
| Raw, Codex reference | 43,125 | 35,849 | **35,085** | 47,808 | **−2.18% [−3.43%, −0.84%]** |
| Full library, Qwen | 20,914 | 20,914 | 20,914 | 20,914 | 0%, identical predictions |
| Full library, Codex reference | 20,914 | **19,264** | 19,744 | 20,403 | **+2.43% [−1.86%, +6.85%]** |

Against the raw starting model, the reference formulas with all inputs retained achieved a gain of 18.64% [6.90%, 28.89%]. The raw-design winner used last week's change in demand scaled by recent ridership, a logarithm of rainfall, and an interaction between rainfall and recent ridership. All three had nonzero coefficients. Both fits still required all 19 original fields to construct their design because the replacements read the original lag and rainfall. Replacing them reduced the number of active coefficients from 47 to 44 and increased MSE. [Exact plans](reference-bank.json) · [Reference metrics](reference/scorecard.json)

The full-design winner dropped the linear date trend and added two demand-change features. It reduced the design from 707 columns with the formulas and all inputs to 646 columns, and the active coefficients from 208 to 201. The trend is derived from the calendar, so this deletion saves no external sensor. The full generic library alone had already reduced baseline MSE by 51.50% against raw Lasso. Neither Qwen's primary removal comparison nor either reference removal comparison reached the 10% practical threshold or halved MSE. [Reference predictions](reference/seoul-predictions.csv.gz) · [Locked choices](reference-selection.json)

Qwen's separate add-only arm lowered raw Seoul MSE to **41,163**, a 4.55% gain [2.56%, 6.15%]. Only `sqrt(lag1)` was active among its three proposed formulas. A training-only classical backward search removed three raw fields and reached MSE 43,108, a 0.04% gain [−0.08%, +0.13%]. [Qwen scores and classical controls](scorecard.json) · [Hourly predictions](seoul-predictions.csv.gz)

## Qwen on all four tasks

Both prompts received the same raw identifiers, scalar grammar, task description and token cap. Each had two attempts per task. The model returned 16 JSON arrays. All 8 add-only plans passed validation. Of the 8 edit plans, 3 exceeded the three-action budget and 3 contained an affine copy of an existing predictor. The 2 valid plans were both for airfoil noise. Across its edit responses Qwen emitted 27 replacements, 4 additions and zero explicit drops. Invalid plans reverted to identity under the frozen rules. For Seoul one response contained eight actions and the other replaced nonnegative wind speed with `abs(wind1)`. [Raw Qwen traces](generations.json) · [Outer-array audit](outer-audit.json) · [Plan audit and validation](selection.json)

| Task and design | Baseline MSE | Independently prompted add-only MSE | Edit MSE | Restore inputs MSE | Gain from removal (95% CI) |
|---|---:|---:|---:|---:|---:|
| Seoul, raw | 43,124.77 | 41,162.72 | 43,124.77 | 43,124.77 | 0% |
| Seoul, full | 20,913.60 | 20,913.60 | 20,913.60 | 20,913.60 | 0% |
| Capital Bikeshare, raw | 3,439.34 | 3,439.34 | 3,439.34 | 3,439.34 | 0% |
| Capital Bikeshare, full | 2,112.24 | 2,112.24 | 2,112.24 | 2,112.24 | 0% |
| Concrete strength, raw | 100.69 | 71.11 | 100.69 | 100.69 | 0% |
| Concrete strength, full | 47.74 | 47.74 | 47.74 | 47.74 | 0% |
| Airfoil noise, raw | 23.17 | 22.97 | 24.26 | 23.91 | −1.48% [−4.17%, +0.95%] |
| Airfoil noise, full | 13.69 | 13.69 | 14.38 | 13.69 | −4.99% [−34.72%, +16.92%] |

Qwen replaced boundary-layer thickness with its square root in both selected airfoil plans. Restoring thickness gave a better point estimate on both designs. The three older tasks reuse holdouts from the prior pilot. The newer Seoul experiment provides one fresh forecast, with two Qwen proposals per arm. Intervals resample 14 paired time blocks on Seoul and condition on the chosen plans. The archive records observed hours without publication timestamps, so the forecast assumes the prior hour's totals and weather are available. [Earlier task definitions](../diverse-features/protocol.md) · [UCI provenance and split code](../../domain_data.py)

## Reproduce

The protocol and Qwen prompts were committed at `8bc769b2`. The team recorded Qwen's choices and both Codex plans at `b5ead162` and locked both sets of validation choices at `80c9b402` before test scoring. The Codex plans were written after seeing Qwen's output strings and before reviewing this experiment's validation or test scores. The frozen Q4_K_M checkpoint ran on local CPU. Model inference and scoring used no paid services and performed no post-training. [Native tokenizer verification](tokenizer-check.json) · [Frozen requests](requests.json)

```bash
study=competition/forecast_pilot/results/feature-edits
python -m competition.forecast_pilot.edit_generation bank \
  --requests "$study/requests.json" --generations "$study/generations.json" \
  --output /tmp/edit-bank.json --audit-output /tmp/edit-outer-audit.json
python -m competition.forecast_pilot.edit_evaluation validate \
  --cache /tmp/uci --proposals /tmp/edit-bank.json --output /tmp/edit-valid
python -m competition.forecast_pilot.edit_evaluation test \
  --cache /tmp/uci --selection /tmp/edit-valid/selection.json --output /tmp/edit-test
```

For the supplemental comparison, pass `reference-bank.json` to validation and its selection to test, using separate output directories. Only the Seoul edit plans change. The committed reference scorecard and predictions contain the Seoul results. The other tasks reproduced their original predictions byte for byte. To resample Qwen, use `python -m competition.forecast_pilot.edit_generation generate` with `--requests`, `--model`, `--runtime` and `--output`. The frozen requests specify the model and llama.cpp revisions. [Generation code](../../edit_generation.py) · [Evaluator](../../edit_evaluation.py) · [Replay checks](replay-checks.json)

The official Halo Hopper image reproduced every validation choice. An independent fit using coordinate descent reproduced every raw Seoul MSE to a relative difference below 1e-10. Ruff and all 248 forecast-pilot tests passed in the image. The repository-wide conventions suite had 762 passes, four skips and one GPT-OSS routing failure that had also occurred on the unmodified competition base. [Checks and software versions](replay-checks.json) · [Clean-base failure](../belgian-prices/replay-checks.json)
