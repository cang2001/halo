# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-14B`
- Hardware: `H200`
- Team lead: @cang2001
- Collaborators: Sungyoon Kim (GitHub: Breathingman), Marc Nasser and Professor Mert Pilanci
- Public final branch: `submission` in `cang2001/halo`

## What changed and why

Qwen3-14B is post-trained to read a table of raw numbers and write a formula that predicts its target column. A model of this size misreads raw numbers, so it is first fine-tuned on arithmetic from the Number Cookbook benchmark to read its data more reliably. It is then trained with GRPO to propose formulas whose constants are fitted by least squares on synthetic numerical tables. Both stages use a rank-128 LoRA adapter, run in Halo's images and load the model through Halo's loading code; the trainers are TRL's `SFTTrainer` and `GRPOTrainer`. The code is in [symbolic_regression/](symbolic_regression/), and the full study, curves and per-dataset outcomes are in [STUDY_14B.md](symbolic_regression/STUDY_14B.md).

## Result

On ten public regression datasets that no training stage used, mean test NMSE over three seeds falls from 0.366 for the base model to 0.324 for the retrained SFT + GRPO adapter. It is lower at two of the three seeds. The gain comes from Building, a dataset of 12 simulated building shapes whose test set holds 3 unseen shapes, where SFT + GRPO is better at every seed. On the other nine datasets it is worse more often than better. Each stage was trained once. A retraining from the committed code regenerated both training sets byte for byte and selected the same SFT epoch with the same validation loss.

## How to reproduce

Score the base model or the trained adapter on one H200 in Halo's `vllm-0.32.0` image:

```bash
pip install -q pandas scipy && python -m competition.symbolic_regression.eval_real_data --adapter none --seed 20261214
pip install -q pandas scipy && python -m competition.symbolic_regression.eval_real_data --adapter angc2/qwen3-14b-numeracy-symreg-grpo --seed 20261214
```

The training commands are in `finetune.command` of the manifest and in the writeup.

## What it builds on

Number Cookbook by Yang et al. (ICLR 2025), whose task generators make the SFT data; GRPO by Shao et al., through TRL; and Qwen3-14B. The evaluation data comes from the UCI repository and statsmodels.

## Limits

One training run per stage and one sampling seed for the reported numbers. Against SFT alone, GRPO improves four datasets and worsens four. SFT validation loss rose after epoch 4 and GRPO validation reward stayed flat, so convergence is not claimed.

## Acknowledgment

- Rules read and accepted by: @cang2001, 2026-12-06
