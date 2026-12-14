# Forecast feature pilot

Can an untuned Qwen propose useful columns for an existing Lasso? Each proposal contains one or two formulas and a rationale for each. The raw-data arm can use the industry return and the equal-weight return across the available industries. The external-data arm also chooses a daily series from Cboe’s live historical index catalog before writing its formulas. This tests discovery within one publisher.

Qwen chose market series for Oil and Banks, but each formula set failed validation in the first experiment. A second experiment compared infix and typed formulas on electronic equipment and retail. One repaired retail set ran and increased forecast error. [Original pilot results](results/README.md) · [Paired formula experiment](results/validity/README.md)

We then gave Qwen the same drafts and asked it to edit only the invalid expressions. Five of nine edits passed. Each successful edit increased development error compared with keeping the formulas that already worked. [Selective repair results](results/selective/README.md)

A matched comparison of Qwen checkpoints used ordinary and grammar-constrained decoding on identical prompts. The grammar made every expression legal. One of twelve constrained translations computed the requested financial quantity, and the larger original checkpoint had slightly higher average forecast error than the smaller one. [Model size and formula constraints](results/capacity-format/README.md)

We also froze three assistant-designed formulas for a 22-session forecast across six new industries. The primary formula reduced pooled error by 17.88% against the starting Lasso. Giving the Lasso the available VIX level alone reduced error by 17.11%. [Feature designs, Qwen proposals and paired uncertainty intervals](results/designed-features/README.md)

The teammate's Dartmouth branch supplies a separate pooled benchmark with fixed feature names and a matched-sparsity control. Its development replay shows how the active-coefficient budget changes the conclusion. [Implementation comparison and replay](results/teammate-comparison.md)

The Beijing PM2.5 study compares selecting catalog columns with writing new time filters, interactions and similarity kernels. Qwen's constructed features and greedy selection produced similar forecast errors. A separate translation test measures how often Qwen expresses a specified kernel correctly. [Beijing results, feature grammar and replay](results/beijing-kernels/README.md)

The scalar evaluator also accepts up to three `add`, `drop` or `replace` actions on original columns. It can restore the same inputs while keeping the proposed formulas, which measures the value of removing an original predictor. On Seoul bike demand, the largest raw-Lasso gain came from keeping the originals alongside the new formulas. [Raw-input editing experiment and replay](results/feature-edits/README.md)

Across ten further tasks, no untuned Qwen fit met the prespecified threshold against a validation-selected conventional model. Codex proposals cut yacht resistance MSE by 56.11% compared with full-library Lasso and by 9.94% compared with boosted trees on four unseen hulls. [Ten-task results, formulas and predictions](results/domain-suite/README.md)

### Using a fitted kernel in another forecasting task

Give the feature parser your catalog and the names of the predictors available at the forecast origin. Each kernel returns a column of similarities between forecast rows and one training landmark. The constructor chooses the signals, kernel family, bandwidth, landmark percentile and optional sum or product. A signed finite impulse response filter can supply a coordinate. Pass each entity's complete ordered history to the transformer so lagged signals can use earlier observations. A point-in-time external series can be a named predictor once it has been joined to that history. [Feature program and fitted-state API](kernel_features.py)

```python
from competition.forecast_pilot.kernel_features import FittedProgram, fit_program, parse_program

# frame holds observations available at each forecast origin. train_mask marks eligible training rows.
specs = parse_program(model_reply, "construction", catalog, input_names=frame.columns)
program = fit_program(specs, frame, train_mask)
extra_columns = program.transform(frame)
restored = FittedProgram.from_dict(program.to_dict())
```

## Forecast and comparisons

At the close of each trading day, predict the log of the mean squared decimal industry return on the next five sessions, with a floor term of `1e-12`. The pilot uses the value-weighted Oil and Banks portfolios. The starting Lasso has three columns, the logs of trailing mean squared returns over 1, 5 and 22 sessions.

Training starts in 2010. Annual forward folds in 2018–2020 tune the Lasso penalty. The prompt receives the starting columns and 2019–2020 forecast-error summaries from models whose penalty was chosen on earlier data. All labels must mature before the end of their split. Each fit imputes and standardizes using its own training rows. An external observation must be dated strictly before the forecast day and within seven calendar days. The downloaded historical series may include later corrections. [Dartmouth portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) · [Cboe daily index series](https://www.cboe.com/tradable-products/vix/vix-historical-data/)

The development period is 2021–2023. All methods score the same eligible forecast dates. Data from 2024 onward are reserved. The pilot compares each proposal with these controls.

- The starting Lasso and a newly constructed fixed dictionary of 34 total columns. The dictionary is a wider benchmark. The teammate’s original dictionary and scored proposals were unavailable for this run.
- Two predeclared classical proposals at each feature budget. Validation MSE selects one before development scoring.
- For each valid external-data proposal, an equal-size control using the selected source level and, for two columns, its five-session change. This measures how much the formula adds beyond finding the series.

Qwen sees two paired sampling seeds in each arm and industry, for eight proposals in total. A malformed proposal earns the baseline forecast. An interrupted model call or inaccessible source is recorded as missing. The trace preserves the original text, including failed answers.

After inspecting the first formula responses and before scoring them, we extended the source diagnostic to every successful lookup. It reports both the level and the level plus its five-session change for each selected series, including when the formula is malformed. Only the generated formula determines the model’s score.

For a CPU replay of the teammate’s model-conditioning idea, give the starting Lasso two additional measured columns, five-day market log variance and 22-day industry downside log variance. Refit each frozen proposal against this expanded starting set on exactly the same dates. This measures how a formula’s incremental value changes with the starting model. Testing whether Qwen changes its proposals in response requires a subsequent generation run with both starting sets in the prompts.

## Reward experiment

Gain is one minus augmented MSE divided by baseline MSE. Dropping all additions and refitting recovers the baseline, so adding this normalized joint importance to gain only rescales it. For each added feature, we also refit after dropping that feature. An addition counts toward the size penalty if its removal costs at most 0.001 of baseline validation MSE, or if it duplicates an earlier proposed column at absolute design-period correlation of at least 0.9999. The report separately flags columns that match the fixed dictionary at the same correlation.

For each pair of proposals, select on validation gain minus 0, 0.0025 or 0.01 per low-contribution addition. Keeping the baseline is also an option. Report each selection’s subsequent development gain. These are pilot settings. Two industries and two proposals per arm give little information about a population-optimal penalty.

## Reproduce the pilot

Run from the repository root with Python 3.11 or newer, pandas 2+, NumPy and scikit-learn. Keep the cache and outputs outside the checkout. New downloads create hashed source receipts. Reusing the same cache verifies and replays the acquired bytes.

```bash
python -m competition.forecast_pilot.pilot prepare --cache /tmp/forecast-cache --output /tmp/forecast-run
```

Generation uses Modal, the pinned Qwen Hub revision and Halo’s verified model loader in the official Hopper 1.3.0 image. The workspace required a payment method for GPU access, so the pilot uses a CPU for untuned feature generation. The CPU caller and container share a 55-minute deadline. The default H100 setting uses a twelve-minute deadline. Both settings save each returned turn, configure zero retries and use a shorter execution timeout. An existing output file prevents accidentally repeating the invocation. [Halo on Modal](../../human-docs/modal.md) · [Modal GPU access](https://modal.com/docs/guide/gpu)

```bash
FORECAST_PILOT_DEVICE=cpu modal run competition/forecast_pilot/modal_generate.py --requests-path /tmp/forecast-run/requests.json --output-path /tmp/forecast-run/generations.json
python -m competition.forecast_pilot.pilot score --cache /tmp/forecast-cache --output /tmp/forecast-run
```

To replay the saved proposals on a local CPU without another model call, copy the original records into a fresh output directory.

```bash
mkdir -p /tmp/forecast-replay
cp competition/forecast_pilot/results/{requests,generations,source_receipts}.json /tmp/forecast-replay/
python -m competition.forecast_pilot.pilot score --cache /tmp/forecast-cache --output /tmp/forecast-replay
```

The scorer checks the request digest, the normalized observations through 2023 and the frozen catalog entries. New dates appended by a publisher leave those forecast-period checks intact. If historical observations change, use the original snapshot cache. Each acquired file has a timestamped source URL and a full-file SHA-256.
