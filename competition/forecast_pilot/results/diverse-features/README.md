# Feature construction across transport, materials and acoustics

Three domain-informed formulas reduced airfoil test MSE from 13.69 to 7.57 when added to a Lasso with the full generic feature library. The 44.7% reduction had a paired 95% interval of 27.0% to 60.8%. Against a classical selector with the same three-feature limit, the Codex designs gained 8.5% on airfoil noise and 4.8% on concrete strength and lost 0.8% on bike demand. None met the prespecified 10% threshold in that comparison. [Frozen choices before test scoring](https://github.com/cang2001/halo-private/commit/8991e7d890fbd64b40eade41a8fe45411dd014e2) · [Full scorecard](scorecard.json)

## Held-out error

The table reports mean squared error in rental counts squared, MPa² and dB². Compare values within a column. Validation chose each proposal and its Lasso penalty. The same winning set was also tested on top of the full library, with the combined model's penalty chosen on validation. [Validation record](selection.json) · [All proposed formulas](proposals.json)

| Method | Bike demand | Concrete strength | Airfoil noise |
|---|---:|---:|---:|
| Raw Lasso | 3,439.34 | 100.69 | 23.17 |
| [Greedy forward selection](#testing-the-greedy-baseline) (up to three additions) | 2,933.19 | 51.14 | 18.64 |
| Untuned Qwen | 3,354.21 | 71.76 | 23.17 |
| Untuned Qwen with two examples | 3,407.50 | 57.74 | 23.17 |
| Codex | 2,955.91 | 48.69 | 17.06 |
| Full library Lasso | 2,112.24 | 47.74 | 13.69 |
| Full library plus Qwen | 2,108.10 | 47.65 | 13.69 |
| Full library plus Qwen with examples | 2,104.08 | 46.69 | 13.69 |
| Full library plus Codex | 2,072.61 | 45.09 | 7.57 |
| Gradient-boosted trees on the original inputs | 2,239.22 | 36.71 | 4.99 |

The bike test covered 3,550 future hours in 23 calendar-week blocks. Concrete used 215 measurements from 86 unseen mixtures. Airfoil used 311 frequencies measured across 22 unseen wind-tunnel conditions. The following intervals resample the 23, 86 or 22 groups together with their paired predictions. Each interval covers one comparison, conditional on the proposed formulas and the split. [Bike predictions](bike-predictions.csv.gz) · [Concrete predictions](concrete-predictions.csv.gz) · [Airfoil predictions](airfoil-predictions.csv.gz)

| Change in test MSE, expressed as a reduction | Bike | Concrete | Airfoil |
|---|---:|---:|---:|
| Codex vs three-feature selection | −0.8% [−7.6, 7.7] | +4.8% [−6.2, 15.3] | +8.5% [−11.0, 25.6] |
| Codex vs strict Qwen | +11.9% [6.1, 18.8] | +32.2% [19.7, 42.8] | +26.3% [4.8, 43.7] |
| Full library plus Codex vs full library | +1.9% [−0.1, 4.8] | +5.6% [−32.9, 29.7] | +44.7% [27.0, 60.8] |

For bike demand, the classical selector chose two workday-specific rush hours and a smoothed ratio of yesterday's same-hour demand to last hour's demand. It beat both proposers. On concrete, Codex combined each binder-to-water ratio with a different curing curve, such as `(cement / water) * age / (age + 5)`. That halved MSE against raw Lasso. Classical selection already reduced it by 49.2%, using only a square-root transform of curing age and a mixture interaction. The two prompt examples improved Qwen's concrete MSE by 19.5% relative to its zero-shot result and increased its bike MSE by 1.6%. [Chosen sets and active coefficients' names](selection.json) · [Paired comparisons](scorecard.json)

On airfoil noise, two Codex formulas kept nonzero coefficients alongside the full 63-column design. One encoded source level as `log(thickness) + 5 * log(speed)`. The other modeled spectral curvature as `sq(log(frequency * thickness / (0.15 * speed)))`. Their combination with the generic library outperformed either alone. A boosted tree achieved the lowest error on this task. [Refit results and active columns](scorecard.json)

## Qwen's airfoil formulas

Every Qwen call returned a JSON array with three strings. All 24 bike and concrete formulas compiled. All 12 airfoil formulas used the undeclared identifier `angle_of_attack`. The prompt described `angle` in prose, and some replies also used `freq` and `pi`. Strict evaluation fell back to raw Lasso. [Original replies](generations.json) · [Per-slot audit](slot-audit.json) · [Upstream tokenizer replay](tokenizer-check.json)

After seeing those names and before seeing the test outcomes, we froze a second scoring rule that translated them into the declared inputs and the numeric value of pi. All 12 formulas then compiled. Alone, Qwen's translated zero-shot set scored 21.04 and the set prompted with examples scored 22.52. Both still trailed three-feature selection at 18.64. Added to the full library, the same sets scored 10.83 and 9.75. Those reductions were 20.9% [11.4%, 28.5%] and 28.8% [3.7%, 48.7%]. This exploratory comparison used the original replies and preserved their mathematical operations. [Translation rule](protocol.md#airfoil-name-translation) · [Frozen translated choices](selection-aliases.json) · [Translated scores](name-translation/scorecard.json)

Adding Codex's formulas to the full library reduced squared error at 18 of the 22 held-out airfoil conditions. Adding Qwen's translated zero-shot formulas reduced it at 17. In a descriptive comparison on that same library, using the Codex set in place of Qwen's translated set reduced MSE by another 30.2% [10.7%, 49.5%]. Using it in place of the translated set prompted with examples reduced MSE by 22.4% [10.4%, 32.1%]. [Paired comparisons from the recorded predictions](independent-check.json)

Airfoil shows that model-designed features can capture a pattern the conventional library misses. The three tasks did not establish a consistent standalone advantage over classical selection. They cover one chronological forecast and two predictions under specified conditions. Whether post-training transfers this behavior to new tasks remains open.

## Experiment

Each proposer had two attempts per task and up to three formulas per attempt. Codex designed its sets from the task descriptions and units. Untuned Qwen3-4B-Instruct-2507 ran on a local CPU. Its second prompt condition added two synthetic worked examples, wall paint area and tank emptying time. Each model saw the available inputs and received no outcome feedback. Only the downstream predictors were fit. The pilot used $0 in Modal and White Circle credits. [Frozen protocol](protocol.md) · [All prompts](requests.json) · [Codex proposals](codex-proposals.json)

Validation MSE chose a whole set and a Lasso penalty. An unusable set could win by reproducing the raw model. The classical selector used training residuals to rank transformations after accounting for all raw columns. Validation chose a prefix of up to three terms. Its candidate library included hinges, squares, signed roots and logarithms, pairwise products and two directions of smoothed ratios. For bikes it also included calendar indicators crossed with workday. Lasso on the full library and gradient-boosted trees measured how well conventional methods used the same information. [Evaluation code](../../domain_evaluation.py)

Bike forecasts roll forward by one hour. They assume the previous hour's recorded demand and weather have arrived. UCI provides local time labels without a release timestamp. In the bike prompt, `hour,dow,month one-hot` describes the calendar indicators in the fitted Lasso. Formulas themselves receive numeric hour, weekday and month. The other tasks predict strength at a specified curing age and noise at a specified operating condition. Each test holds out whole mixtures or wind-tunnel conditions. [Data and split implementation](../../domain_data.py)

The three datasets are licensed under CC BY 4.0. UCI credits Hadi Fanaee-T for Bike Sharing, I-Cheng Yeh for Concrete Compressive Strength, and Thomas Brooks, D. Pope and Michael Marcolini for Airfoil Self-Noise. [Bike Sharing](https://doi.org/10.24432/C5W894) · [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) · [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C)

## Verification

An independent reconstruction from the three source CSVs matched every test row, cluster, and target, as well as the saved errors and paired intervals. The upstream tokenizer reproduced the 1,918 input tokens and 1,218 generated tokens across the 12 native calls. The generation trace and the four project-scoped coding traces are both available. [Independent score checks](independent-check.json) · [Tokenizer checks](tokenizer-check.json) · [Coding traces](coding-trajectories.tar.gz) · [Trace scan](trajectory-receipt.json)

The official Halo Hopper 1.3.0 image on a local CPU repeated validation from a clean copy of the pretest commit. It chose the same sets, penalties and tree settings and reproduced all Lasso test MSEs to within 0.000001. The tree MSE differed by 1.32 for bike demand and 0.80 for concrete between scikit-learn 1.8.0 on the host and 1.9.0 in the image. Both builds produced the same method rankings within those two tasks. Ruff and all 222 forecasting tests passed in the image. [Replay and test receipts](replay-checks.json)

The repository-wide CPU conventions suite recorded 762 passes, four skips and one GPT-OSS routing test failure. The same test failed on the unmodified competition base in the earlier clean-base check. [Base reproduction](../belgian-prices/replay-checks.json)

## Testing the greedy baseline

From the checkout root, run the selector on a synthetic target with a known interaction.

```bash
python -m pytest -q competition/forecast_pilot/test_domain_evaluation.py -k test_forward_selects_incremental_interaction
```

The test plants `3 * x * v` in the target and expects `product/x/v` first. In a copy of the fixture and test, try `3 * x**2` in its place and expect `square/x`. [Worked test](../../test_domain_evaluation.py)

To rank features on your own data with the concrete task's numeric library, supply a training DataFrame of predictors and an aligned target Series. This gives the training ranking before validation chooses how many terms to keep. [Selector implementation](../../domain_evaluation.py)

```python
from competition.forecast_pilot.domain_evaluation import _Columns

assert X_train.index.equals(y_train.index)
columns = _Columns(X_train, n=len(X_train), task="concrete")
ranked = columns.forward(y_train.to_numpy(dtype=float))
```

In `selection.json`, open `payload.tasks.<task>`. The first `methods.selection.selected_prefix` entries of `forward_order` are the additions chosen for refitting. On concrete, training ranked `signed_sqrt/age`, `product/plastic/coarse`, and `square/age` in that order. Validation kept the first two. The refitted baseline's held-out MSE is at `tasks.<task>.methods.selection.mse` in `scorecard.json`. [Validation choices](selection.json) · [Test scores](scorecard.json)

## Reproduction

From the checkout root, run the following commands on CPU. Supply an external cache directory. The loader downloads three public, SHA-256-pinned CSVs on first use. The test command can also take the committed selection receipt.

```bash
study=competition/forecast_pilot/results/diverse-features
python -m competition.forecast_pilot.domain_evaluation validate \
  --cache /tmp/domain-data --proposals "$study/proposals.json" --output /tmp/domain-valid
python -m competition.forecast_pilot.domain_evaluation test \
  --cache /tmp/domain-data --selection /tmp/domain-valid/selection.json --output /tmp/domain-test
```

To reproduce the name-translation comparison, substitute `proposals-aliases.json` for `proposals.json`, or pass the committed `selection-aliases.json` directly to the test command.

You can replay the original Qwen replies into formula slots without loading the model.

```bash
python -m competition.forecast_pilot.domain_generation bank \
  --requests "$study/requests.json" --generations "$study/generations.json" \
  --output /tmp/domain-qwen-bank.json --audit-output /tmp/domain-slot-audit.json
```

To sample again, provide the pinned Q4_K_M file and the native llama.cpp b13056 server. The trace records the weight digest, binary digests, seeds, sampling parameters, and unedited completions. [Generation code](../../domain_generation.py) · [Quantized checkpoint](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/tree/ae44f08e1392f39c0e474af10c3ff8355c8b6688)

```bash
python -m competition.forecast_pilot.domain_generation generate \
  --requests "$study/requests.json" --model "$QWEN_GGUF" --runtime "$LLAMA_SERVER" \
  --output /tmp/domain-generations.json
```
