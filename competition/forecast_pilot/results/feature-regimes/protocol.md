# Where could designed features beat classical models?

Prior knowledge should matter most when data cannot teach a model the shape of the response: when training data are scarce, or when test conditions lie beyond the training range. This study measures both regimes on the nine grouped tasks of the classical-ceiling study, with the same frozen LLM proposals, candidates, selection rule and paired intervals. The three rolling forecasts are excluded, because subsampling or re-splitting them would change what each forecast origin can see. [Ceiling protocol](../classical-ceiling/protocol.md)

## Learning curves

Validation and test rows stay as in the original splits. Each run keeps a random 10%, 25% or 50% of the training groups, at least two, and runs the full ceiling selection on that subset, then scores the frozen choices on test. Ten repeats per fraction use seeds 20261208 to 20261217. The full-data point is the ceiling study itself.

For each task and fraction, report the median and range across repeats of the held-out MSE reduction of each Codex and Qwen plan and policy against the strong champion, and the number of repeats in which a policy keeps an active proposed formula and reduces MSE by at least 10%. This is descriptive. The pattern prior knowledge predicts is a gain that grows as the fraction shrinks.

## Range splits

All rows of a task are reassigned along one input fixed for its physical role: model year for fuel economy, shell weight for abalone, alcohol for wine, temperature for burned area and for power output, Froude number for yacht resistance, relative compactness for heating load, frequency for airfoil noise, and age for concrete. The lowest 60% of rows train, the next 20% validate and the top 20% test; rows sharing a value share a partition. Groups keep their original identifiers for the bootstrap, so a hull or a fire cell can appear on both sides of a boundary. This tests extrapolation along the axis, not transfer to unseen designs.

The decision rule is the ceiling study's, applied once per task: the policy keeps an active proposed formula, reduces held-out MSE by at least 10% against the strong champion, and the lower limit of its familywise interval exceeds zero. The family is the nine tasks.

## Verdict across the studies

A task has meaningful room for LLM-designed features over classical methods if it passes the ceiling study's rule, passes the range-split rule, or shows a median policy gain of at least 10% with that gain in at least eight of ten repeats at some training fraction. Name masking then tests whether such a gain depends on knowing what the variables mean. A task that passes none of these has no demonstrated room under the conditions tested.

## Disclosures

Before this protocol was written, the range axes were checked for empty partitions on the full data, using inputs only. Speed was first chosen for airfoil but has four distinct values, and its top value holds more than 20% of rows; frequency replaced it. Relative compactness leaves two building geometries in test, which limits that task's inference. No outcome of a subset or range split was computed before this protocol was committed.

The first launch, from the commit that added this protocol, stopped when the certified Lasso path refused the full-library fit on the building range split: coordinate descent ended with a duality gap of 1.16 × 10⁻⁶ against the 10⁻⁶ certificate. Partial outputs of that launch were deleted without being read; its logs, which list only finished jobs, are kept. The fix continues coordinate descent with a tighter tolerance whenever the first correction misses the certificate, and still raises if the gap will not certify. Earlier studies never reached that branch, so their results are unchanged. Both studies then ran again from the fixed commit. The range splits finished. The learning curves stopped after 93 of 270 jobs because the neural network's early stopping holds out 10% of training rows and a small subset left too few. Early stopping now applies only from 50 training rows; every ceiling-study training set has at least 180, so its candidates are unchanged. The partial curve outputs were again deleted unread, and the curves ran again from that fix.

Both studies run natively on macOS arm64 CPU (Python 3.13, NumPy 2.3.2, scikit-learn 1.7.2) with single-threaded numerical libraries. The ceiling study's official runs use the Halo image; the earlier boosted trees differ by up to 1.4% between these library versions, so cross-study comparisons of a single task carry that tolerance.
