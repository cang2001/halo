# Feature construction across three domains

Can a language model give Lasso three new predictors that beat selecting three from a generic library? This pilot measures performance before post-training. The three tasks and all Codex proposals were chosen from descriptions and units before any validation or test scores were available.

| Task | Information available at prediction | Held-out observations |
|---|---|---|
| Next-hour Capital Bikeshare rentals | Calendar at the target hour, demand at exact prior hours, and weather through the previous completed hour | Train through March 2012, validate April through July, test August through December. Drop hours missing an input. |
| Concrete compressive strength in MPa | Quantities of seven ingredients and the specified curing age | Assign whole mixtures to train, validation, and test. All ages of a mixture stay together. |
| Airfoil sound level in dB | Frequency, attack angle, chord length, airspeed, and boundary-layer displacement thickness | Assign whole wind-tunnel conditions to splits. All frequencies at a condition stay together. |

The last two tasks predict outcomes at specified conditions. Both assign about 60%, 20%, and 20% of distinct designs to the three splits using a hash of the inputs. The three datasets are public and may have appeared in model pretraining. Each proposer gets the same task information and columns. Bike demand already has recent, daily, and weekly lags, and the linear baseline includes calendar indicators. [Hadi Fanaee-T, Bike Sharing](https://doi.org/10.24432/C5W894) · [I-Cheng Yeh, Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) · [Brooks, Pope and Marcolini, Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C)

## Proposals

Each proposer supplies two sets of up to three scalar formulas per task. Untuned Qwen3-4B-Instruct-2507 runs locally with four-bit weights, with seeds 17 and 83. A second arm gives the same model two examples of formulas from unrelated synthetic tasks. Codex supplies two domain-informed sets per task. It uses the same operations, inputs, and feature budget. None of the proposers see target values, residuals, validation feedback, or test results. No external observation is added to any arm.

The proposed bike features represent workday commuting peaks and scale daily or weekly changes by recent demand. For concrete, the proposals combine binder-to-water ratios with different curing times. For airfoil noise they combine frequency, thickness, and speed into a dimensionless frequency and model the curvature of the sound spectrum. [Exact Codex formulas](codex-proposals.json)

A formula can use arithmetic, numeric constants, and the scalar functions `sq`, `pos`, `abs`, `log`, `sqrt`, `exp`, `sin`, and `cos`. Both Qwen arms return a JSON array. Invalid responses receive no retries. Each valid slot can contribute a predictor after the training-data checks for degeneracy.

## Comparison

Validation MSE chooses one entire set per proposer and its Lasso penalty. Classical controls are raw-input Lasso, training-only forward selection of up to three transformations, Lasso on the full generic transformation library, and gradient-boosted trees on the original inputs. The library includes univariate curves and pairwise interactions. Adding each proposer's winning set to the full library tests whether construction contributes beyond a wider selection budget. The classical methods can examine more candidates than either language model.

Freeze all selected formulas and hyperparameters before test scoring, then refit on training and validation together. Report all three tasks and both Qwen conditions. Measure the relative reduction in held-out MSE as `100 * (1 - MSE_method / MSE_comparator)`. Resample paired predictions by calendar week or by whole design for a descriptive 95% interval. Intervals are per comparison and conditional on these proposals.

Before scoring, we define a material construction win as a reduction of at least 10% against three-feature selection with the interval above zero. Count how often even the point estimate reaches 50%, a separate and more demanding threshold. The difference between Codex and untuned Qwen estimates how much a better proposer could gain on the same inputs. The demonstration arm tests whether examples alone change Qwen's proposals. A post-training claim requires a trained model evaluated on fresh tasks.

## Airfoil name translation

After collecting the replies and before opening any test outcomes, we added one exploratory comparison. Every airfoil proposal used the name `angle_of_attack`, which the evaluator does not recognize. Some also used `freq` or `pi`. Translate exactly these three whole identifiers to `angle`, `frequency`, and the number `3.141592653589793` in the original Qwen airfoil formulas. Preserve their structure, constants, order and proposal budgets. Run the same validation selection and freeze the resulting choices alongside the primary ones before scoring. Both Qwen arms still receive their original strict scores. [Original proposals](proposals.json) · [Translated proposals](proposals-aliases.json) · [Per-slot audit](slot-audit.json)
