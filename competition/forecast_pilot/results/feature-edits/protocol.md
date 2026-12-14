# Does omitting a raw predictor help beyond transforming it?

The primary experiment forecasts Seoul public-bike rentals one hour ahead. The model sees the hour, weekday, month, workday flag and date trend at the target hour, demand at exact lags of 1, 2, 24, 25, 168 and 169 hours, and eight weather measurements from the previous completed hour. Forecasts include shutdown and low-demand hours. Training ends June 30, 2018. July and August select the model. September through November form the untouched test period. Each test forecast can use outcomes that would already be known at its forecast origin. [S. Easwaramoorthy, UCI Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R)

Three exploratory comparisons reuse the earlier Capital Bikeshare hourly demand, concrete strength and airfoil sound tasks, with the original splits. Results for those holdouts had been seen before this protocol. Each concrete mixture and airfoil test condition stays in one split. [Earlier protocol and sources](../diverse-features/protocol.md)

## Actions

Frozen Qwen3-4B-Instruct-2507 receives the task, the allowed identifiers and units, and the scalar grammar. Seeds 17 and 83 each produce up to three actions per task and permission setting, with 240 output tokens per response. Qwen sees no examples from the benchmark, demand observations or error scores. Both prompts show examples from unrelated tasks. No retries, aliases or repairs enter the comparison.

- `["add", expression]` adds a formula computed on the original measurements.
- `["drop", field]` removes the field and its automatic representations. No explicit formula in the plan can read it.
- `["replace", field, expression]` removes the same representations and adds a formula that reads the named field. The original measurement remains available to explicit formulas in that plan.

Plans apply simultaneously. Each source can be dropped or replaced once. The add-only prompt permits only the first action. The edit prompt permits all three actions. A schema error, unknown name, invalid dependency, training-constant expression or affine copy of a raw predictor or another proposed formula invalidates the whole plan. A valid formula already present in the enlarged baseline is counted once. A malformed outer response yields identity and is recorded separately. Keep the original response and the reason for each rejection.

## Fits and comparisons

Run each arm against two standardized Lasso designs. The raw design includes all original inputs and calendar indicators on demand tasks. The full design also includes automatic univariate curves, pairwise products and ratios, and interactions between calendar indicators and binary fields. Rebuild the design from surviving sources after every edit, including when screening for duplicate columns. All explicit formulas read the original input frame.

Validation MSE chooses between identity and either sampled plan for each arm and design. Search the same penalty grid for each plan, at fractions 1, .3, .1, .03, .01, .003, .001 and .0003 of the training maximum. Numerical ties within 1e-12 times the larger of one and the minimum MSE favor identity, then seed 17, then seed 83, with stronger penalties preferred within a plan. Fix formula eligibility, generic knots and support using training inputs. Freeze validation choices before scoring test labels. Refit coefficients, imputation and standardization on training and validation combined.

For each chosen edit, fit two counterfactuals with their own validation-selected penalties. One restores all original and automatic columns while keeping exactly the same formulas. The other applies only the removals. Also score the best sampled edit before the identity safeguard and the two corresponding counterfactuals. Compare the two independently prompted arms under the same proposal budget. A classical raw-design comparator orders up to three source-block deletions by the smallest increase in training ordinary least-squares residual error and selects the prefix on validation.

The primary comparison is the chosen edit against the same formulas with all inputs retained, on the raw Seoul design. Define percentage improvement as `100 * (1 - MSE_edit / MSE_comparator)`. A material win requires a point estimate of at least 10% and a paired 95% interval above zero. Report the 50% threshold separately. Resample entire paired seven-day blocks anchored on December 1, 2017 for Seoul, weeks for Capital Bikeshare, and physical input groups for concrete and airfoil, using 5,000 bootstrap draws. Intervals condition on the sampled proposals and chosen model. Also report restored-input comparisons on the full design, MSE against baseline and the independent add-only arm, active coefficient counts, and which raw measurements the pipeline must still obtain. This pilot tests two frozen proposals per arm. The gain attributable to post-training requires another evaluation.

## Supplemental Seoul plans

After inspecting Qwen's action strings, Codex wrote two Seoul plans to ensure the comparison includes executable omissions and replacements. Qwen had proposed no explicit drops. Its first Seoul edit exceeded the action limit and its second used the absolute value of an already nonnegative wind speed. Qwen's validation run had finished, but its scores and all real test outcomes were unopened when these formulas were specified.

The first plan drops the linear date trend because extending a winter-to-summer slope into autumn may overpredict demand. It adds last week's hourly change on workdays and yesterday's hourly change scaled by recent demand. The second plan replaces last week's preceding-hour count with a demand-scaled weekly change, replaces rainfall with a logarithm, and adds an interaction between recent demand and rain. Constants were chosen from the units without fitting. [Exact proposals](reference-bank.json)

Apply the same identity safeguard, penalty selection, matched keep/mask refits, and test intervals to these two plans. Slots 17 and 83 identify the first and second Codex plans in the replay file. Only the Seoul edit slots change. Report this experiment separately as a test of the action space.
