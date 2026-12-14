# Do LLM-designed features beat a strong classical ceiling?

The ten-task screen and the three-domain pilot compared LLM formulas with a narrow conventional set: Lasso on raw inputs, greedy or full use of a generic library (squares, signed logs and roots, hinges, pairwise products and ratios), boosted trees with 15 or 31 leaves, and naive forecasts. This study asks whether the gains reported there survive a stronger classical comparison, and whether an automated search with the LLMs' budget finds the same features. No new LLM proposals are generated. [Ten-task protocol](../domain-suite/protocol.md) · [Three-domain protocol](../diverse-features/protocol.md)

## Tasks and data

All thirteen earlier tasks, with their original loaders, splits, groups and frozen proposals: the ten suite tasks and airfoil, concrete and Capital Bikeshare. Arms keep their original names (Qwen task-only and residual-conditioned arms in the suite, Qwen zero-shot and example-prompted arms in the pilot, and Codex in both). Airfoil uses the strict original proposals, not the translated names. [Suite proposals](../domain-suite/proposals.json) · [Pilot proposals](../diverse-features/proposals.json)

The test partitions were scored once before, for those studies. Every proposal was frozen before that scoring. None of the new classical candidates has been fitted to a test row, and the choices below are frozen on validation before any test row is opened.

## Candidates

Every candidate is fitted on training rows and scored on validation, then the frozen choice is refitted on training and validation rows to predict test.

| Candidate | Grid |
|---|---|
| Earlier conventional set | Unchanged: raw, greedy and full-library Lasso, boosted trees (15 or 31 leaves), naive forecasts |
| Random forest, 300 trees | Minimum leaf 1 or 5, feature fraction 1 or 0.5 |
| Boosted trees, 500 iterations | 7, 15, 31 or 63 leaves, learning rate 0.03 or 0.1 |
| Neural network, two layers of 64 | L2 penalty 1e-4, 1e-2 or 1, early stopping |
| RBF kernel ridge (Nyström, 800 components) | Width 0.03, 0.1 or 0.3 divided by input count, ridge 1e-3 or 1e-1 |
| Additive cubic splines plus all pairwise products, Lasso | 4 or 8 knots, linear extrapolation |
| Polynomial Lasso | Degree 2, 3, 4 or 6; a basis over 3,500 columns is skipped and recorded |
| Expression search | Two sets of at most three formulas, each fitted on raw inputs or on the full library |

Spline and polynomial Lasso use the same eight penalty ratios as every other Lasso, solved by coordinate descent; the certified path used elsewhere refuses these wide, collinear bases. A fit that ends with a convergence warning is kept and flagged. Every model is seeded with 20261207 and runs single-threaded, so predictions replay exactly.

The expression search is the classical counterpart of an LLM proposer. It writes formulas in the same grammar, and they are screened and fitted by the same code as LLM formulas. For each input it forms powers 2 to 6 and, where the training values allow, square root, logarithm, reciprocal, absolute value or positive part. Binary inputs are not transformed. It ranks these by how much training residual they explain beyond the raw inputs, forms pairwise products of the 40 strongest across different inputs, and greedily selects three formulas from the whole pool on training rows. The first set removes the raw inputs' span before ranking; the second removes the full library's span. Validation then treats the two sets exactly like an LLM arm's two sets.

## Selection

Validation MSE chooses, with ties favoring the earlier entry:

- the **classical champion**, among the earlier conventional set (this reproduces the earlier screens' incumbent);
- the **strong champion**, among the earlier set, every new candidate and the expression search;
- each proposer's **plan**: its best feature set, whether or not it beats a champion;
- each LLM **policy**: the strong champion or that proposer's feature sets, whichever validates better. Qwen's policy pools all of its prompts.

## Decision rule

The primary comparisons are the Codex and Qwen policies against the strong champion on held-out MSE, one per task and proposer. A task shows meaningful progress from LLM-designed features over classical methods when the policy keeps an active proposed formula, its held-out MSE is at least 10% lower, and the lower limit of its familywise interval exceeds zero. The family is the thirteen tasks, so the familywise interval is two-sided at 1 − 0.05/13. Intervals use 10,000 paired whole-group bootstrap draws with seed 20261207, as before.

Secondary and exploratory: strong versus classical champion (how much the earlier incumbent understated classical methods), each LLM plan against the search plan (LLM versus classical features at an equal budget), each LLM plan forced against the strong champion, and the earlier policy comparisons re-run against the classical champion.

## What this study cannot settle

A held-out win here is still conditional on the earlier, small test samples; yacht has four test hulls and building three geometries. Whether a gain depends on training size, extrapolation or the meaning of variable names is tested separately by learning curves, range-based splits and name masking.

## Disclosures

Before this protocol was written, the validation stage ran locally on all thirteen tasks to measure run time and to check that the earlier Lasso candidates reproduced (they agree to 2.3 × 10⁻¹⁴ relative; the earlier boosted trees differ by up to 1.4% between scikit-learn 1.7.2 locally and 1.9.0 in the image). After that run, the spline and polynomial solver changed from the certified path to coordinate descent because the certified path refused some bases; forests became single-threaded to make replays exact; and the two forced-plan comparisons were added to the secondary list. No test row was loaded. The official validation and test runs use the Halo Hopper 1.3.0 image on x86-64 CPU with networking disabled, from a clean archive of the commit that adds this protocol.
