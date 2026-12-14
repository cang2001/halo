# Does Qwen know the laws it fails to use?

Strong models beat the classical search where a physical law sets the shape of the response: yacht resistance and concrete strength out of range, and building heating load, where hiding the variable names removed the frontier model's gain. Qwen's formulas did not reach those levels and did not change when names were masked. This study separates two explanations. Either Qwen lacks the knowledge, which post-training on these tasks cannot supply, or it has the knowledge and rarely turns it into a feature, which reinforcement learning can amplify when good samples occur. [Masking study](../feature-masking/README.md) · [Regime study](../feature-regimes/README.md)

## Knowledge probe

Qwen answers two questions per task at seeds 17 and 83, with the pinned Q4_K_M checkpoint, llama.cpp build 13056, temperature 0.7 and up to 512 output tokens. The questions describe the physics in general terms and never mention the datasets.

The law question asks Qwen to describe the relationship. Claude Opus 5.5 grades each answer against fixed rubric items, true or false, in a call with no tools or settings; an answer whose grading fails counts every item false.

| Task | Rubric items |
|---|---|
| Yacht resistance | rises with Froude number; rises much faster than linearly |
| Concrete strength | falls as the water-to-cement ratio rises; names Abrams' law or an exponential or inverse dependence; rises quickly at early ages, then slowly |
| Heating load | scales with U-value times area times temperature difference; more window area raises the load; more envelope per volume raises the load |

The expression question asks for a formula on a final `EXPRESSION:` line, which is checked numerically. `^` is read as a power and `math.` or `np.` prefixes are removed.

- **Yacht:** between Froude numbers 0.30–0.35 and 0.40–0.45, the later rise must be at least the ratio a fourth power gives (2.23).
- **Concrete:** strength at w = 0.4 must exceed w = 0.6 at 28 days; at w = 0.5 strength must rise from 7 to 28 days and be concave across 7, 28 and 49 days.
- **Heating load:** heat loss must be positive, rise with window area and with window U-value, and double when all three areas double, within 1%.

Qwen **knows** a law when both law answers pass every rubric item and at least one of its two expressions passes.

## Sampling check

Qwen draws 32 replies, seeds 1001 to 1032, to the exact prompts of the earlier screens: the yacht and heating-load task-only prompts, and the concrete prompt with and without its format demonstration. Each reply's set is fitted as in the ceiling study, on the raw and full bases, and its validation MSE is the lower of the two. No test row is read. Yacht and concrete use the range split, where the strong-model gain appeared; heating load uses the original split.

For each prompt, report how many of the 32 sets keep an active formula and:

- **beat the search:** validation MSE below the classical search plan's;
- **reach the reference:** validation MSE within 10% of the best Codex or frontier set (Codex only for concrete);
- **are law-shaped:** for yacht, a formula whose rise over Froude numbers 0.30 to 0.45, with other inputs at training medians, is at least as steep as a fourth power, in either sign; for concrete, a formula with a division that has water on one side and cement on the other. Heating load has no shape rule.

Also report the unbiased pass@k for k = 1, 4, 8, 16 and 32. A prompt is **amplifiable** when at least 2 of 32 sets reach the reference.

## Reading the results

| Knows the law | Amplifiable | Reading |
|---|---|---|
| yes | yes | Elicitation gap: reinforcement learning on validation gain has samples to amplify |
| yes | no | Translation gap: the knowledge is there but does not reach the formulas; supervised examples may help |
| no | no | Knowledge gap: post-training on these tasks is unlikely to close it |
| no | yes | Search luck: useful sets arise without stated knowledge |

These are descriptive readings for three tasks, not a test with a familywise error rate.

## Disclosures

No probe answer, sample or score existed when this protocol was committed. The validation-stage results of the earlier studies, including which sets reached which validation MSE, were known. The rubrics and expression checks were written by Claude, which also grades the law answers.
