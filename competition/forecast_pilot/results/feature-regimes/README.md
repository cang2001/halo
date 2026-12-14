# Where designed features beat classical models

**Two tasks have room for LLM-designed features, and both need the model to extrapolate or to learn from very few examples.** On range splits, Codex's formulas passed the preregistered rule on yacht resistance and concrete strength, and Qwen's passed on concrete. On learning curves, Codex's policy passed the cross-study rule on yacht at 10% of the training hulls. Every other task and regime showed no room. [Protocol](protocol.md) · [Range scorecard](ranges-scorecard.json) · [Curve scorecard](curves-scorecard.json)

## Range splits

Each task trains on the lowest 60% of rows along one physical input and is tested on the top 20%. Held-out MSE, lower is better; a dagger marks a policy that passed.

| Task (axis) | Classical champion | Strong champion | Codex plan | Qwen plan | Classical search plan |
|---|---:|---:|---:|---:|---:|
| Fuel economy (model year) | 13.42 | 86.72 (degree-2 polynomial) | 18.90 | 19.17 | 28.00 |
| Abalone (shell weight) | 7.726 | 7.956 (kernel ridge) | 7.482 | 7.459 | 932.8 |
| Wine (alcohol) | 0.5204 | 0.5204 (Lasso) | 0.6194 | 0.5198 | 0.5204 |
| Burned area (temperature) | 2.557 | 2.804 (polynomial) | 2.557 | 2.557 | 2.557 |
| Power output (temperature) | 24.32 | 24.32 (Lasso) | 23.88 | 24.29 | 22.84 |
| Yacht (Froude number) | 230.7 | 59.43 (polynomial) | **15.11** † | 392.0 | 90.10 |
| Heating load (compactness) | 32.43 | 32.43 (Lasso) | 32.43 | 32.43 | 32.43 |
| Airfoil (frequency) | 26.55 | 6.856 (neural network) | 32.40 | 51.61 | 51.61 |
| Concrete (age) | 705.9 | 2,910 (search) | **371.8** † | **578.1** † | 2,910 |

On yacht, Codex's policy cut MSE by 74.6% against the strong champion, familywise lower limit +56.0%. Its active formulas are the eighth power of the Froude number and its fourth power over slenderness: resistance rises steeply with speed, which a polynomial or a residual search fitted on slower hulls does not carry past the training range. On concrete, Codex's three formulas combine a water-to-binder ratio with a logarithmic maturity in age (Abrams' law), and cut MSE by 87.2% (lower limit +80.8%); Qwen's demonstration-prompted set cut it by 80.1% (lower limit +71.8%). Here validation picked a classical search set whose cubic and quartic terms exploded on older concrete.

Airfoil is the counterexample: the neural network extrapolated best, and every formula set was worse than it. Heating load has two test geometries, and every method chose the same model.

## Learning curves

Each run keeps 10%, 25% or 50% of the training groups, selects on the original validation rows and scores the original test rows; ten repeats per fraction. The table lists the median policy gain against the strong champion and the number of repeats in which the policy kept an active proposed formula and cut MSE by at least 10%. Tasks and fractions not shown had a median gain of zero or less and no more than one such repeats for either proposer at every fraction.

| Task | Fraction | Training rows | Codex median (range) | Codex repeats ≥10% | Qwen median | Qwen repeats ≥10% |
|---|---:|---:|---:|---:|---:|---:|
| Yacht | 10% | 28 | **+54.9%** (+1 to +100) | **9 of 10** | 0 | 0 |
| Yacht | 25% | 42 | +14.3% (−146 to +84) | 5 of 10 | 0 | 0 |
| Yacht | 50% | 84 | 0 | 0 | 0 | 0 |
| Airfoil | 10% | 85 | +9.1% (−30 to +34) | 5 of 10 | 0 | 0 |
| Concrete | 25% | 145 | 0 (−27 to +22) | 2 of 10 | 0 (−2 to +20) | 1 of 10 |

Yacht at 10% meets the cross-study threshold for Codex. The gain fades as data grow, as prior knowledge predicts; at the full training set it is gone. Qwen never met the threshold: on yacht its plan was worse than the classical search at every fraction, by a median of 33% to 165%.

## Verdict

| Task | Ceiling | Range split | Learning curve | Room for LLM features |
|---|---|---|---|---|
| Yacht resistance | no | Codex | Codex at 10% | **yes, for Codex** |
| Concrete strength | no | Codex, Qwen | no | **yes, out of range** |
| The other seven | no | no | no | not shown |

The answer to "where can an LLM beat classical methods" on these data is narrow: when the test lies beyond the training range along an axis with a known physical law, or when a handful of examples must teach a steep response. Within the training range, with the data these tasks provide, classical models match the proposed formulas. Qwen reaches the bar only on concrete.

## Limits

Range splits put a hull or a fire cell on both sides of a cutpoint, so they test extrapolation along the axis rather than transfer to new designs. Each regime ran once, with the ceiling study's single-split validation, which picked failing flexible models in both regimes. Codex is the frozen proposer of the earlier screens. Both studies ran natively on macOS arm64; two earlier launches stopped on solver issues described in the protocol, and their partial outputs were deleted unread.

## Reproduce

From a clean archive of commit `ca5c96e8` for the curves and `bdbb0652` for the ranges, with the suite and domain caches of the ceiling study:

```bash
python -B -m competition.forecast_pilot.regime_study ranges --suite-cache SUITE --domain-cache DOMAIN \
  --suite-proposals competition/forecast_pilot/results/domain-suite/proposals.json \
  --domain-proposals competition/forecast_pilot/results/diverse-features/proposals.json --output OUT --workers 6
```

Replace `ranges` with `curves` for the learning curves. Per-task range selections and predictions are in [ranges](ranges/).
