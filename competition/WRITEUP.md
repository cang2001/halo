# Teaching Qwen3-14B to read numbers before it writes formulas

Team lead: @cang2001

Collaborators: Sungyoon Kim (GitHub: Breathingman), Marc Nasser and Professor Mert Pilanci

Model: [angc2/qwen3-14b-numeracy-symreg-grpo](https://huggingface.co/angc2/qwen3-14b-numeracy-symreg-grpo) · Data: [angc2/qwen3-14b-numeracy-symreg-data](https://huggingface.co/datasets/angc2/qwen3-14b-numeracy-symreg-data) · Code: [cang2001/halo, branch `submission`](https://github.com/cang2001/halo/tree/submission)

## What we did and why

We post-trained Qwen3-14B to look at a table of raw numbers and write a formula that predicts the target column. A model of this size often misreads the numbers it is given: it compares magnitudes wrongly, mishandles decimals and scientific notation, and loses track of scale. A formula proposed from misread data is wrong before any fitting starts. So we first trained the model on arithmetic, to give it a better grasp of the raw data it is fed, and only then trained it to reason toward a formula.

## Method

The work has two training stages on `Qwen/Qwen3-14B` at revision `40c06982`, both with a rank-128 LoRA adapter.

1. **Numeracy SFT.** 1,024 examples from the Number Cookbook benchmark: finding the larger number, addition, subtraction and multiplication over integers, decimals and scientific notation. The loss is cross-entropy on the answer and end-of-sequence tokens only, with thinking off, learning rate 2e-5, batch 16 and 7 warm-up steps. A separate set of 128 examples picks the checkpoint; validation loss was lowest after epoch 4 and rose for the next six epochs, so we kept epoch 4. The point of this stage is the one above: a model that handles numbers more reliably should read a data table more reliably.
2. **Symbolic-regression GRPO.** Starting from the SFT adapter, the model sees anonymous numerical tables from synthetic regression tasks and writes formulas with free constants such as `c0*exp(c1*x5)`. The constants are fitted by least squares on 144 visible rows, and 48 other rows give the reward `max(0, 1/(1+NMSE) - 0.001 × formula size)`, where size counts the nodes of the formula's syntax tree. Eight formulas are sampled per task with thinking on, four tasks per round, with TRL's clipped GRPO: ratio clip 0.8 to 1.2, no KL term, learning rate 5e-6. Six held-apart synthetic tasks chose step 32.

Both stages ran in Halo's `hopper-1.3.0` image, generation in its `vllm-0.32.0` image, and model loading used Halo's loading code (`finalize_loaded_model`). The trainers are TRL's `SFTTrainer` and `GRPOTrainer`.

## Results

The evaluation uses 10 public regression datasets the model never trained on. For each dataset the model sees 144 training rows as numbers, with no column names, and writes 8 formulas. Constants are fitted on those rows, the validation rows pick one formula, and test NMSE is measured on all 8,126 test rows without refitting. NMSE is test MSE over the target's variance; lower is better.

### Three seeds on the retrained model

We scored the base model and the retrained SFT + GRPO adapter at three seeds. A seed fixes which 144 fitting rows each prompt shows and seeds the sampling, and both models run in the same job at each seed.

| Mean test NMSE | Seed 20261214 | Seed 20261215 | Seed 20261216 | Mean |
|---|---:|---:|---:|---:|
| Base model | 0.3300 | 0.3130 | 0.4538 | 0.3656 |
| SFT + GRPO | 0.3070 | 0.3225 | 0.3433 | 0.3243 |
| Base model, without Building | 0.3266 | 0.3328 | 0.3862 | 0.3485 |
| SFT + GRPO, without Building | 0.3346 | 0.3489 | 0.3481 | 0.3439 |

The mean over three seeds is 11.3% lower for SFT + GRPO, but it is lower at only two of the three seeds. The one result that holds at every seed is Building: 0.361 to 0.058, 0.135 to 0.085 and 1.062 to 0.300. Without Building the mean is 1.3% lower, and lower at one seed of three. Across all 30 dataset-and-seed pairs, SFT + GRPO is better on 11, tied on 4 and worse on 15. The base model's mean moves from 0.313 to 0.454 between seeds, so the spread between seeds is larger than the gain. We read this as a consistent gain on Building and no measured gain elsewhere.

### The original study run, one seed

| Dataset | Base model | Numeracy SFT | SFT + GRPO |
|---|---:|---:|---:|
| Wine Quality | 0.6172 | 0.7178 | 0.6173 |
| Yacht | 0.0089 | 0.0173 | 0.0173 |
| Building | 0.3606 | 0.2170 | 0.0812 |
| Auto MPG | 0.2298 | 0.1941 | 0.2444 |
| Abalone | 0.5508 | 0.5460 | 0.5374 |
| Power Plant | 0.0755 | 0.0755 | 0.0755 |
| Forest Fires | 1.0877 | 1.0784 | 1.0923 |
| Appliances | 0.2517 | 0.2508 | 0.2509 |
| Traffic | 0.1089 | 0.0875 | 0.0888 |
| CO₂ | 0.0092 | 0.0097 | 0.0032 |
| **Mean** | **0.3300** | **0.3194** | **0.3008** |

Mean test NMSE falls 8.8% from the base model to SFT + GRPO. Most of the gain comes from Building and CO₂; Yacht, Auto MPG and Forest Fires get worse. This is one training run per stage and one sampling seed, so there is no confidence interval.

Almost all of that gain comes from one dataset, Building, and Building is a poor measuring stick here. It is the UCI Energy Efficiency data: simulated heating loads for 12 building shapes. The split is by building, so formulas are fitted on 7 shapes, chosen on 2 and tested on 3 unseen ones. Its shape columns are exactly redundant, since surface area equals wall area plus twice the roof area. A formula that uses them linearly extrapolates wildly to new shapes: plain linear regression scores a test NMSE of 67.7, and even the fitting-row average scores 1.41. Most of the 8 sampled formulas score above 1 on every model, and the result turns on whether one of them happens to be good. The trained models produced good Building formulas more often than the base model did: 2 or 3 of 8 below 0.25, against at most 1 of 8. Eight samples tested on 3 buildings cannot settle that.

| Mean test NMSE | All 10 datasets | Without Building |
|---|---:|---:|
| Base model | 0.3300 | 0.3266 |
| Numeracy SFT | 0.3194 | 0.3308 |
| SFT + GRPO | 0.3008 | 0.3252 |

Without Building, SFT + GRPO is within 0.5% of the base model.

We retrained both stages from the committed code on December 13 and evaluated the new adapters the same way.

| Mean test NMSE | Study | Retrained | Retrained, without Building |
|---|---:|---:|---:|
| Base model | 0.3300 | 0.3300 | 0.3266 |
| Numeracy SFT | 0.3194 | 0.4107 | 0.3212 |
| SFT + GRPO | 0.3008 | 0.3070 | 0.3346 |

Both training sets came out byte for byte the same, and SFT picked the same epoch with the same validation loss, 0.358627. The base model chose the same formula on all 10 datasets, so the evaluation itself repeats exactly. The retrained adapters chose different formulas. Retrained SFT got worse on Building (1.216 against 0.217), and retrained SFT + GRPO got better there (0.058 against 0.081). The retrained SFT + GRPO again beats the base model overall, by 7.0% this time. Without Building it is 2.4% worse. One more run is evidence that Building decides the mean, and it does not show a gain on the other nine datasets.

One more number does not fit yet. The one-command evaluation in this repo, given the same prompts and seed, scored the base model 0.436 instead of 0.330. We have not found the cause. The numbers above come from the study's own evaluation launcher.

What did not work as well: SFT validation loss rose after epoch 4, and the GRPO validation reward stayed flat (0.339 at step 0, 0.355 at step 32, 0.339 at step 52), so we do not claim that GRPO converged.

## What we take from this

The results are mixed. Over three seeds the trained model's mean test NMSE is 11.3% lower than the base model's, but it is lower at only two of the three seeds, and one dataset, Building, carries the gain. On the other nine datasets we measured no gain.

Two things still suggest that a mid-sized Qwen model can be post-trained for this task. The Building gain held at every seed, on buildings the model never saw, where plain linear regression and most sampled formulas fail badly: the trained model found formulas that carry over to new shapes more often than the base model did. And the method runs end to end and repeats: both training sets regenerate byte for byte, and for a fixed model the evaluation repeats exactly. We read it as a signal worth following, not a result we can claim yet.

What would settle it:

- More seeds and more samples per dataset. The base model's mean moves from 0.313 to 0.454 between seeds, more than the gain we measured.
- Several training runs per stage. Two runs of the same SFT code scored 0.217 and 1.216 on Building.
- GRPO from the base model with no numeracy stage, to tell whether the arithmetic training helps at all. The code already has this cell, `grpo_only`; we did not run it.
- A larger evaluation suite, so that no single dataset decides the mean.
- Longer GRPO training. Validation reward stayed flat over 52 steps.

## How to reproduce

Score the base model or the trained adapter on one H200 inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0`:

```bash
pip install -q pandas scipy && python -m competition.symbolic_regression.eval_real_data --adapter none --seed 20261214
pip install -q pandas scipy && python -m competition.symbolic_regression.eval_real_data --adapter angc2/qwen3-14b-numeracy-symreg-grpo --seed 20261214
```

Train both stages on Modal:

```bash
python -m competition.symbolic_regression.numeracy_data --cookbook-source <number_cookbook at 46aefaaf> --output <dir>/numeracy
modal run competition/symbolic_regression/modal_numeracy_sft.py --dataset <dir>/numeracy --run <name>
python -m competition.symbolic_regression.dataset --output <dir>/law-export
python -m competition.symbolic_regression.matrix_tasks --source <dir>/law-export --output <dir>/matrix
python -m competition.symbolic_regression.matrix_factorial_protocol --dataset-root <dir>/matrix --output <dir>/protocol --model Qwen/Qwen3-14B --training-cells sft_grpo
modal run competition/symbolic_regression/modal_matrix_factorial.py --dataset <dir>/matrix --protocol <dir>/protocol --output <dir>/grpo --config competition/symbolic_regression/matrix-sft-grpo-qwen3-14b.yaml --workspace <your workspace>
```

The generated SFT and GRPO training files are byte-identical to the study's recorded hashes.

## Third-party materials

- Qwen3-14B: `Qwen/Qwen3-14B`, revision `40c069824f4251a91eefaf281ebe4c544efd3e18`.
- Number Cookbook by Yang et al., ICLR 2025, arXiv:2411.03766; code at commit `46aefaafb2651d5a14853c2c475f3f390b4be78b`, GPL-3.0.
- GRPO by Shao et al., arXiv:2402.03300, through TRL.
- TRL, PEFT and vLLM 0.32.0, inside Halo's images.
- Evaluation data, downloaded from the original sources and checked by hash: from the UCI repository, Wine Quality red, Yacht Hydrodynamics, Energy Efficiency #242, Auto MPG #9, Abalone #1, Combined Cycle Power Plant #294, Forest Fires #162, Appliances Energy #374 and Metro Interstate Traffic Volume #492; and Mauna Loa CO₂ from statsmodels 0.14.5.

## Platforms used

- Modal: H200 GPUs for both training stages and the evaluation.
- Hugging Face: the model, the training data and this writeup.
