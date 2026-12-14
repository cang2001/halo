# Protocol for law-training pilot 2

Committed before any reply to these prompts is sampled or scored. The pilot answers a reviewer's critique of the first pilot. That pilot had only 13 training stories. It scored whole sets against raw Lasso, so one useful formula could carry two redundant ones. And its prompt showed nothing of where a baseline still fails.

## Tasks

Training draws 600 tasks from 43 stories in 8 families. These are the first pilot's 13 stories plus 30 in `law_stories.py`, which add exponential growth and cosine laws. No story belongs to a held-out family (saturation, hinge, root). The run refuses any training card that names an evaluation input or word. The 60 held-out synthetic tasks and the 4 real tasks (yacht, concrete, airfoil, building) are the first pilot's, on the same range splits.

## Baseline and prompt

The baseline is greedy + Lasso. It takes the raw inputs plus up to three generic features: squares, logs, roots, hinges, pairwise products and ratios. Forward selection ranks them on the training rows, as in the ten-task suite. The validation rows choose how many to keep and the Lasso penalty.

Each prompt adds a short summary of this baseline, built from training rows only. It names the features chosen, gives the out-of-fold R² over five folds, and gives the mean error in each third of each input's training range. The prompt then asks for up to three formulas that fix what the baseline misses beyond the training range, or `[]` if none would help. Inside the training range the baseline's errors are small on most tasks, so the summary may carry little signal.

## Training targets

A task's candidates are the formulas in the trained model's own eight replies and in one Claude Opus 5.5 reply to the same prompt. Starting from greedy, formulas are added one at a time, each time the candidate that lowers the task's out-of-range error most. A formula is kept only if it cuts the current error by at least 10% and removes at least 1% of greedy's own error. At most three are kept. A task whose candidates add nothing gets `[]` as its target. Each training task gives one target, and 10% of the tasks are held out of training, as in the first pilot.

## Models and training

Qwen3-4B-Instruct-2507 and Qwen3-14B (thinking off) each get their own targets and one LoRA. Training uses Halo's SFT recipes from the first pilot (`law-sft-qwen3-4b-lora.yaml`, `law-sft-qwen3-14b-lora.yaml`) at training seed 0. Each model is sampled eight times per prompt with sampling seed 7.

## Scoring and the primary rule

A reply's formulas are added to the greedy design, refit with the Lasso and scored on the out-of-range test rows. The ratio is that error over greedy's own. An empty, declined or unread reply scores 1, and a set passes at a ratio of 0.9 or less.

For each model, on the 60 held-out tasks, tuning helps when two intervals clear zero. The 95% task-bootstrap interval for the tuned minus base mean log ratio must lie below zero, and the interval for the pass rate must lie above zero. Declined and unread rates are reported for every model. A gain counts as content only if base reads at least 95% of its replies, since otherwise format alone could produce it. The real tasks, and the share of targets that are `[]`, are reported and do not decide the rule.

## Amendment 1, a second 14B seed and a reward-spread check

Committed before either runs. The 14B LoRA trains again at training seed 1 on the same rows and is sampled with sampling seed 7. The seed-0 result replicates when, at seed 1, both intervals of the primary rule clear zero against base on the 60 held-out tasks.

The spread check decides whether GRPO from the tuned model is worth running. It draws 300 new tasks from the same 43 stories with seed 20261215, none of them a training task, and samples base 14B and both tuned 14B models eight times per prompt. Each reply is rewarded by minus the log of its error ratio against greedy + Lasso, clipped as in the first pilot's GRPO. GRPO goes ahead when the seed-0 tuned model's median within-task spread of rewards is at least half of base's and fewer than 30% of its tasks give eight equal rewards. Both tuned seeds are reported.

## Amendment 2, scoring with least squares

Committed before any reply is scored this way. The replies already sampled are scored again with least squares in place of the Lasso, in the greedy baseline and in the fit that adds a reply's formulas. The greedy prefix is chosen by least squares fitted on the training rows and scored on the validation rows. Each fit uses an intercept and standardized columns, on training and validation rows together, as in amendment 11 of the first pilot. No model is trained or sampled for this.

The result holds under least squares for a 14B seed when both intervals of the primary rule clear zero against base on the 60 held-out tasks. Both 14B seeds, 4B and the real tasks are reported.

## Amendment 3, training and scoring with least squares

Committed before any model trains on these targets. The SFT targets are selected again by the same forward rule, judged against greedy fitted by least squares as in amendment 2, from the same candidate formulas. The prompts are unchanged, so the baseline summary in each prompt still describes greedy + Lasso and only the targets differ. The new targets differ from the Lasso ones on 213 of 600 tasks. The 14B LoRA trains on them at training seeds 0 and 1 with the same recipe and is sampled with sampling seed 7.

The replies are scored with least squares as in amendment 2. The result holds for a seed when both intervals of the primary rule clear zero against base on the 60 held-out tasks. Both seeds, the real tasks and the same replies scored with the Lasso are reported.

## Amendment 4, a reward-spread check under least squares

Committed before the models trained in amendment 3 are sampled on the fresh tasks. Both seeds are sampled eight times on the 300 fresh tasks of amendment 1, beside the base replies already drawn there. Each reply is rewarded by minus the log of its error ratio against greedy fitted by least squares, clipped as in the first pilot's GRPO. GRPO from the seed-0 model goes ahead under the rule of amendment 1: a median within-task spread of rewards at least half of base's, and fewer than 30% of its tasks giving eight equal rewards. The share of replies whose ratio exceeds 10, a blow-up, is reported for each model.
