# Law-training quick test protocol

This test asks whether a small LoRA fine-tune of Qwen3-4B-Instruct-2507 on synthetic physical-law tasks makes it write features that extrapolate better on law families and real tasks it never trained on. It decides whether to spend the remaining time on a full Halo training run. It is committed before any Qwen sample or Claude reply is drawn.

## Tasks

`law_tasks.py` holds 19 cover stories in 9 law families. Each task draws 240 rows with random constants, multiplicative noise of 3% to 10%, and a random subset of distractor inputs. A range split along the law's axis puts the lowest 60% of rows in training, the next 20% in validation and the top 20% in test.

- Training uses 300 tasks from 6 families: steep powers, Arrhenius, log-time, inverse square, exponential decay and products of powers (seed 20261210).
- Evaluation uses 60 tasks from 3 held-out families: saturation, hinge and square root (seed 20261211), plus the real tasks yacht, concrete, airfoil and heating load on the range splits of the regime study.
- No training card may name an evaluation input or use the words yacht, hull, concrete, airfoil, heating, building, resistance or strength. `prepare` refuses to run otherwise.

Prompts use the ten-task screen's format: title, description, inputs with meanings and units, the grammar instruction and the unrelated format example. Qwen sees no data rows.

## Scoring

A feature set is fitted beside the raw inputs with a standardized Lasso. Alpha is chosen on validation from 13 values, the model is refit on training and validation rows, and the set is scored on test rows. Its ratio is its test MSE over the plain Lasso's. A formula that fails to parse or compile is dropped, and a reply with none scores a ratio of 1. Base and tuned replies go through the same reader, which also reads an array inside a code fence.

## Training rows

Base Qwen draws 8 replies per training task on one Modal H100, with temperature 0.7, top-p 0.8 and top-k 20. Claude Opus 5.5 gives 2 replies per training task. For each task, at most 2 distinct sets are kept, in order of ratio, and only if every formula is valid and the ratio is at most 0.9. Each kept set becomes one SFT row whose assistant turn is the formula array. Halo's `sft.py` trains a rank-32 LoRA for 3 epochs with `law-sft-qwen3-4b-lora.yaml` on the Halo 1.3.0 Hopper image, with training seed 0.

## Comparison and decision rule

Base and tuned Qwen each draw 8 replies per evaluation task with the same sampling settings and seed 7. A task's score is the mean over its replies of the log ratio, and of passing (ratio at most 0.9).

The primary result is the tuned-minus-base difference on the 60 held-out synthetic tasks, with a 95% interval from 10,000 task-level bootstrap draws. The fine-tune counts as a significant improvement when the interval for the mean log ratio lies below zero and the interval for the pass rate lies above zero. The four real tasks are reported per task with the same statistics, as a secondary result: four tasks cannot carry a significance claim.

A full run goes ahead if the primary result is significant. If it is not, the write-up reports the negative result.

## Known limits

- Training includes steep powers and log-time laws, which share shapes with yacht and concrete. Gains there may reflect a shape prior, not new skill. The held-out families carry the primary claim for this reason.
- The real tasks' test rows were already scored in the regime study. Neither model was tuned on them.
- One training seed and one sampling seed, so this test can only screen.
- Claude writes some training targets, so the tuned model partly distils Claude.

## Amendment 1, ablation and strong baseline

Committed after the first comparison failed the primary rule, and before either check below runs. The first run's result stands as reported. These checks explain it and do not replace it.

**Ablation.** The same rows are rebuilt without the steep-power family (`--exclude power`, folder `sft-no-power`), and the LoRA is retrained with the same recipe, training seed 0 and sampling seed 7. If yacht's gain came from the steep-power stories, the ablated model's yacht pass rate should fall back toward base (12%). If it stays near the full model's (88%), the gain transferred from other families.

**Strong baseline.** Base, tuned and ablated replies are rescored against the best of the ceiling study's classical grids: forests, boosted trees, a neural network, kernel ridge, splines and polynomial Lasso. The model is chosen on validation, refit on training and validation rows, and scored on test. The feature-set model is unchanged. The decision rule from the first run is applied to the held-out synthetic tasks against this baseline, for tuned and ablated each against base. Real tasks stay secondary.

Neither check can turn the first result into a pass. A full run would need a new protocol.

## Amendment 2, Qwen3-8B

Committed before any Qwen3-8B sample. The test reruns end to end on `Qwen/Qwen3-8B`, the next larger Qwen3 model, to see whether a larger model learns the skill the 4B model did not. Qwen3-8B has no instruct-only release, so it runs with thinking off (`enable_thinking=False`) in sampling and in training. Its chat template then puts an empty think block before every answer, in the prompt and in the training rows alike.

Everything else is unchanged: the same frozen requests (sha256 `6f3a475f…`), sampling settings and seeds, rejection rule, recipe apart from the model, and decision rule. The 8B training rows come from its own 8 replies per task plus the same 600 Claude replies, so no new Claude call is made. Scores are reported against both the plain Lasso and the strong classical baseline, and the primary rule is applied to the 8B tuned model against the 8B base. The 4B and 8B base models are also compared, descriptively.

## Amendment 3, reading object arrays

Committed after the base Qwen3-8B replies were drawn and before any 8B reply was scored or used for training. Base 8B often answers with an array of objects, such as `[{"feature_name": "area", "formula": "a*b"}]`, and the frozen reader read only 559 of its 2,400 training replies and 54 of its 512 evaluation replies. Scored that way, a tuned model could win by learning the format alone, which the shared reader exists to prevent.

The reader now also takes an array of objects as their `formula` fields, or as their only fields when each object has one. It then reads 2,063 and 435 of those replies. It reads every one of the 3,936 Qwen3-4B replies exactly as before, so the 4B results stand unchanged. The 8B training rows are built with this reader.

## Amendment 4, format checks for Qwen3-8B

Committed after the 8B result and before either check runs. Base 8B parsed fewer replies than tuned 8B (82% against 92% on the held-out tasks), so its gain may come from format alone. Two checks separate format from content.

**Format control.** A second 8B LoRA trains with the same recipe, seed and tasks on rows that teach the format only. Each training task gets as many rows as the tuned set kept for it, drawn at random from base 8B's own parsed replies and written as plain string arrays, with no selection by score (folder `sft-format-control`). Tuned is compared with this control on the held-out tasks.

**Forced format.** Base, tuned and control each answer the evaluation prompts with every reply opened by `["`, which forces an array of strings. Tuned is compared with base under this start.

The gain counts as content when tuned beats both the control in normal decoding and base under the forced start, by the primary rule: on the 60 held-out tasks against the plain Lasso, the interval for the mean log ratio lies below zero and the interval for the pass rate lies above zero. If the control matches tuned and the forced start closes the gap, the gain is format. Any other pattern is reported as mixed. Scores against the strong baseline are reported too.

## Amendment 5, Qwen3-14B

Committed before any Qwen3-14B sample. The test reruns on `Qwen/Qwen3-14B` with thinking off, as for 8B, on the same frozen requests, sampling settings, seeds, rejection rule, reader and Claude replies. The recipe differs from the 8B recipe only in the model.

The format checks of amendment 4 are part of the primary rule here. Base 14B is sampled with and without the `["` start, the tuned and format-control LoRAs are trained, and both are sampled both ways. The gain counts as content only when tuned beats the format control in normal decoding and beats base under the forced start, each by the interval rule on the 60 held-out tasks against the plain Lasso. Tuned against base in normal decoding is reported, and does not count alone.

## Amendment 6, a second 14B training seed

Committed before the second seed runs. The tuned and format-control LoRAs for Qwen3-14B are trained again with training seed 1, on the same rows and recipe, and sampled with sampling seed 7 in normal decoding and under the `["` start. Base 14B does not depend on the training seed, so its replies are reused.

The 14B log-ratio effect counts as replicated when, at seed 1, tuned beats the format control in normal decoding and beats base under the forced start, each with the interval for the mean log ratio below zero on the 60 held-out tasks against the plain Lasso. Pass rates against both baselines are reported, and the primary rule's verdict at seed 0 stands.

## Amendment 7, 14B trained on its own sets

Committed before the self-only run trains. The 14B tuned set took 440 of its 561 rows from Claude, so its gain may be distillation. A second 14B LoRA trains at seed 0 with the same recipe on rows selected by the same rule from 14B's own eight sets per task only (folder `sft-self`, 451 rows from 246 tasks). A format control matched to it takes the same number of random parsed base replies per task (folder `sft-self-format-control`). Both are sampled in normal decoding and under the `["` start.

Self-training counts as helping when, on the 60 held-out tasks against the plain Lasso, the self-only model beats its matched format control in normal decoding and beats base under the forced start, each with the interval for the mean log ratio below zero. Pass rates against both baselines are reported, and so is the self-only model against the Claude-trained model at seed 0.

## Amendment 8, offline GRPO on 14B's own sets

Committed before the GRPO run trains. A 14B LoRA trains with Halo's offline GRPO on 14B's own replies, with no Claude reply and no selection. Each of the 270 training tasks gives one group of its eight base replies. A reply's reward is minus the log of its error ratio against the plain Lasso on that task's out-of-range rows, clipped to ratios between 0.001 and 10. An unread reply scores as ratio 1. Advantages are the inverse normal of the ranks within each group, groups with tied rewards are dropped, and there is no KL term. The recipe is `law-grpo-qwen3-14b-lora.yaml`: LoRA r32 on the same seven projections, learning rate 5e-5, two epochs, 32 replies per step, training seed 0. The model is sampled in normal decoding and under the `["` start, with sampling seed 7.

GRPO counts as helping when, on the 60 held-out tasks against the plain Lasso, it beats base in normal decoding and beats base under the forced start, each with the interval for the mean log ratio below zero. Base 14B read every reply, so a format control is not needed. Pass rates against both baselines are reported, and so are GRPO against the self-only SFT model and against the Claude-trained model at seed 0.

## Amendment 9, a second GRPO training seed

Committed before the second seed runs. The offline GRPO LoRA for Qwen3-14B trains again with training seed 1 on the same groups and recipe, and is sampled with sampling seed 7 in normal decoding and under the `["` start. Base replies are reused.

The GRPO log-ratio effect counts as replicated when, at seed 1, GRPO beats base in normal decoding and under the forced start, each with the interval for the mean log ratio below zero on the 60 held-out tasks against the plain Lasso. Pass rates against both baselines and the four real tasks are reported.

## Amendment 10, GRPO with per-feature credit and a KL anchor

Committed before any run of this arm trains. The gain reward scores a set as a whole, and the Lasso zeroes a useless feature at no cost, so a reply padded with features that add nothing scores the same as the useful feature alone. The credit reward starts from the gain reward and subtracts 0.5 for each proposed feature that does not contribute: one that fails to compile, or whose removal raises the set's log error ratio on that task's out-of-range rows by 0.01 or less. An unread reply is charged for three such features. The penalty was set to 0.5 from the training groups alone, before any training or evaluation: it reorders 100 of the 270 groups and changes the best reply in 38, while the rank correlation with the gain reward stays at 0.92.

Seed 1 of amendment 9 drifted, so this arm also anchors the policy: a KL term with coefficient 0.04 against the base model (the LoRA with its adapters off) and a learning rate of 2e-5. The recipe is `law-grpo-kl-qwen3-14b-lora.yaml`, otherwise the same as amendment 8. The reward and the anchor change together, so this arm cannot say which of the two caused any change.

Three LoRAs train at seeds 0, 1 and 2 on the same groups, folder `grpo-credit`, and each is sampled with sampling seed 7 in normal decoding and under the `["` start. The arm counts as helping when both hold:

1. Averaging each held-out task's score over the three seeds (the `pool` stage), the interval for the mean log ratio against the plain Lasso lies below zero against base, in normal decoding and under the forced start.
2. No single seed is worse than base on that measure in normal decoding, meaning an interval for the mean log ratio lying wholly above zero.

Pass rates against both baselines, the four real tasks and each seed's own comparison are reported.

## Amendment 11, scoring with unregularized regression

Committed before any reply is scored this way. The Lasso zeroes a feature that adds nothing, so its score cannot show padding. The replies already sampled are scored again with ordinary least squares in place of the Lasso. The fit uses an intercept and standardized columns, on training and validation rows together, since nothing is tuned. The ratio compares that error with least squares on the raw inputs alone, on the same out-of-range test rows. No model is trained or sampled for this.

The credit-reward GRPO arm of amendment 10 counts as helping under least squares when both hold:

1. Averaging each held-out task's score over the three seeds, the interval for the mean log ratio lies below zero against base, in normal decoding and under the forced start.
2. No single seed is worse than base in normal decoding, meaning an interval wholly above zero.

Pass rates, the four real tasks, and the unanchored GRPO, self-only SFT and Claude-trained models under least squares are reported.

## Amendment 12, GRPO with a least-squares reward

Committed before any run of this arm trains. Three 14B LoRAs train with the anchored recipe of amendment 10 (`law-grpo-kl-qwen3-14b-lora.yaml`, KL 0.04, learning rate 2e-5) at seeds 0, 1 and 2. The groups are the same base replies, folder `grpo-ols`. The reward is minus the log of a reply's least-squares error ratio on its task's out-of-range rows, scored as in amendment 11, clipped to ratios between 0.001 and 10, with an unread reply scored as ratio 1. There is no per-feature penalty: least squares keeps a weight on every column, so a padded set already pays for its useless features. Within groups this reward ranks replies with a mean correlation of 0.65 against the Lasso gain reward, and picks a different best reply in 75 of 270 groups. Each model is sampled with sampling seed 7 in normal decoding and under the `["` start.

Least squares is the primary metric for this arm. It counts as helping when both hold:

1. Averaging each held-out task's least-squares score over the three seeds, the interval for the mean log ratio lies below zero against base, in normal decoding and under the forced start.
2. No single seed is worse than base in normal decoding, meaning an interval wholly above zero.

Lasso scores, pass rates, the four real tasks, and the seed-averaged comparison with the credit-reward arm of amendment 10 under least squares are reported.

## Amendment 13, the reader takes a formula under `feature`

Written after a reviewer found the gap, and after the rescoring it describes. The reader took a formula from an object's `formula` field or its only field, so an 8B reply such as `[{"feature": "...", "description": "..."}]` read as empty. It now takes the first string field among `formula`, `feature` and `expression`. Compared reply by reply, the change alters 276 of the 5,472 saved 8B replies and none of the 4B, 14B or Claude replies, so every 4B and 14B result stands.

Rescored against the plain Lasso, base 8B reads 34 more of its 480 held-out replies (40 unread instead of 74) and its pass rate rises from 49.2% to 55.0%. Tuned against base 8B: mean log ratio -0.34 (95% interval -0.69 to +0.01), pass rate +12.3 points (+4.0 to +20.4). The 8B result of amendment 2 no longer meets the primary rule. The format checks of amendment 4 are unchanged: tuned against the format control -0.04 (-0.42 to +0.37), and tuned against base under the forced start -0.08 (-0.39 to +0.24). The 8B training rows were built with the earlier reader and are not rebuilt; the scores against the strong baseline are not rerun.
