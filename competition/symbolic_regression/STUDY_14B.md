# Qwen3-14B post-training study

The [three-page report](results/14b-20261213/Qwen3-14B_SFT_GRPO_Study.pdf) records the completed December 13, 2026 study: training setups and losses, measured training curves, and evaluation on ten application datasets. The base is `Qwen/Qwen3-14B`, revision `40c069824f4251a91eefaf281ebe4c544efd3e18`.

Number Cookbook SFT used 1,024 examples across integer, decimal, and scientific-notation max/add/subtraction/multiplication tasks. It optimized answer-and-EOS cross-entropy with prompt tokens masked and thinking disabled. The rank-128 LoRA adapter used AdamW, learning rate `2e-5`, batch 16, and seven warmup steps followed by constant learning rate. Validation used 128 separate examples; a fixed 256-example training probe provided comparable epoch losses.

The selected SFT checkpoint is epoch 4 / step 256, where validation NLL was 0.358627. Six subsequent complete epochs had worse validation NLL; epoch 10 ended at 0.501170, while training-probe NLL fell to 0.200064. This supports selecting the earlier checkpoint and identifies overfitting under these settings. The training-loss convergence criterion did not pass. The recorded stop involved external cancellation and finalization; the archived trainer itself stops on training stability or its epoch budget. The report uses the 11 complete-epoch records, excluding the later interrupted updates.

GRPO continued the selected SFT adapter on synthetic numerical-matrix tasks, with eight sampled expressions per task and four tasks per fresh rollout round. Explicit constants were fitted only on 144 visible rows; 48 separate rows determined continuous reward, `max(0, 1/(1+NMSE) - 0.001*AST_nodes)`. Stock TRL clipped GRPO used group-standardized advantages, token probability ratios clipped at `0.8–1.2`, per-completion averaging, `beta=0`, AdamW at `5e-6`, batch 8, and thinking enabled. Four optimizer updates followed each fresh round. Test rows and the application datasets did not enter these updates.

GRPO performed 52 updates across 13 rounds and stopped at its wall-time budget, before the planned minimum of 64 updates. Six separate synthetic validation tasks selected step 32. Their mean reward over all eight candidates was 0.3392157 at step 0, 0.3552345 at step 32, and 0.3387519 at step 52. Weight changes and nonzero gradients are verified, but three validation checks do not establish convergence. Fresh-round rewards involve different tasks, and the signed policy loss is not regression error.

## Application evaluation

The three fixed policies were evaluated on the prior application suite using its original grouped or chronological splits. Every task exposed 144 deterministically selected training rows; imputation and maximum-absolute-value scaling used those rows only. All validation rows selected one of eight generated formulas, and all 8,126 test rows per policy were evaluated without refitting or reselection. Inputs, task ordering, pinned model, and generation seed `20261214` were matched across policies. Prompts contained anonymous numerical matrices rather than dataset names or reference equations.

NMSE is test MSE divided by fitting-target variance, with the existing normalized variance floor `1e-12`; lower is better. The mean weights datasets equally. Forest retains the prior suite's `log1p(area)` target. Full precision, selected formulas, and other metrics are in [evaluation_comparison.csv](results/14b-20261213/evaluation_comparison.csv).

| Dataset | Test rows | Original | Cookbook SFT | SFT + GRPO |
|---|---:|---:|---:|---:|
| Wine Quality | 327 | 0.617185 | 0.717779 | 0.617279 |
| Yacht | 56 | 0.008852 | 0.017307 | 0.017307 |
| Building | 192 | 0.360612 | 0.217022 | 0.081247 |
| Auto MPG | 77 | 0.229767 | 0.194097 | 0.244370 |
| Abalone | 836 | 0.550770 | 0.545962 | 0.537409 |
| Power Plant | 1,912 | 0.075456 | 0.075456 | 0.075456 |
| Forest Fires | 130 | 1.087688 | 1.078449 | 1.092315 |
| Appliances | 3,853 | 0.251749 | 0.250754 | 0.250938 |
| Traffic | 273 | 0.108892 | 0.087453 | 0.088802 |
| CO₂ | 470 | 0.009191 | 0.009750 | 0.003237 |
| Equal-weight mean | 8,126 | 0.330016 | 0.319403 | 0.300836 |

The selected GRPO policy's mean NMSE is 5.813% lower than SFT and 8.842% lower than the original model. Against SFT, four datasets improve, four worsen, and two are numerically tied. This is one training run per stage and one frozen set of eight candidates per policy and task; no repeated-seed uncertainty estimate or universal transfer claim follows. The ten application datasets are separate from synthetic training and checkpoint selection. Future protocol decisions informed by these results must acknowledge their exploratory status.

## Reproduction

The compact [evidence bundle](results/14b-20261213/README.md) preserves the original PDF, plotted CSVs, source records, and hashes. Regenerate its figures in the project's Python environment with:

```sh
python -m competition.symbolic_regression.report_14b \
  --runs-root competition/symbolic_regression/results/14b-20261213/runs \
  --output /tmp/qwen3-14b-study
```

[sft_convergence.py](sft_convergence.py) and [sft_train.py](sft_train.py) package the archived SFT implementation with package imports. [real_data_protocol.py](real_data_protocol.py) and [real_data_evaluate.py](real_data_evaluate.py) define application preparation and scoring. Earlier arithmetic comparisons and thinking controls are documented separately in [MATCHED_EVALUATION.md](MATCHED_EVALUATION.md) and [THINKING_EXPERIMENT.md](THINKING_EXPERIMENT.md).

Exact GRPO checkpoint resume remains disabled because restoration of remote rollout state has not been validated. The reported results describe the completed study.
