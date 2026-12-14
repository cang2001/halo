# Does Qwen know the laws it fails to use?

**On yacht resistance Qwen lacks the law. On heating load it can state the law and rarely writes it as a feature. On concrete it states and writes the law often, and validation scores those sets the same as the classical search.** None of the three falls cleanly into "post-training can amplify what is already there". [Protocol](protocol.md) · [Probe grades](replies/probe/grades.json) · [Sampling scorecard](sampling.json)

| Task | Law answers, rubric items passed | Expressions passing | Knows (preregistered rule) | Sets beating search | Sets reaching reference | Law-shaped sets | Amplifiable |
|---|---|---|---|---:|---:|---:|---|
| Yacht resistance | rises: 2 of 2; steep: 1 of 2 | 0 of 2 | no | 0 of 32 | 0 of 32 | 0 of 32 | no |
| Heating load | conduction: 0 of 2; glazing: 2 of 2; compactness: 2 of 2 | 2 of 2 | no | 2 of 32 | 1 of 32 | no rule | no |
| Concrete, no demonstration | 3 items, each 2 of 2 | 1 of 2 | yes | 4 of 32 | 18 of 32 | 16 of 32 | yes |
| Concrete, with demonstration | same answers | same | yes | 4 of 32 | 18 of 32 | 8 of 32 | yes |

Sets are scored on validation rows only: the range splits for yacht and concrete, and the original split for heating load. The reference is the best Codex or Claude Opus 5.5 set on the same rows.

## Yacht resistance

Asked how residuary resistance changes between Froude numbers 0.125 and 0.45, one answer said "the rate of increase slows down" at higher speeds, the opposite of the wave-making rise that makes the curve steep. Both expressions were `Fn ** 2.5`, below the fourth-power threshold. None of the 32 sampled sets held a formula as steep as a fourth power in the Froude number, none beat the classical search on validation (best 47.76 against the search's 35.88), and none came near the strong-model sets (11.30). Reinforcement learning has nothing here to amplify, and supervised examples from these tasks would teach the answer to one dataset, not the physics behind it.

## Heating load

Qwen explained correctly that windows lose more heat than walls and that a less compact building loses more, and both expressions were sums of U-value times area. The grader marked the conduction item false in both answers; neither answer states heat loss as U-value times area times temperature difference in words, so the preregistered rule records "does not know"; the expressions show Qwen can write the relationship. Even so, only 2 of 32 sampled sets kept an active formula, and one of them reached the reference. One success in 32 is below the preregistered threshold of two. This is the clearest translation gap: the knowledge exists, and the feature prompt rarely draws it out.

## Concrete strength

Qwen named Abrams' law in both answers, and 16 of 32 plain-prompt sets divided water by cement or the reverse. 18 of 32 sets came within 10% of Codex's validation MSE, which makes the prompt amplifiable under the preregistered rule. Validation cannot support that verdict. On this range split, Codex's sets and the classical search scored almost alike on validation (33.14 against 33.24), yet on test Codex's best set scored 371.8 and the search's 2,910. Validation, drawn from the middle of the age range, does not measure extrapolation to the oldest concrete, so a reward computed on it would not tell Qwen's useful sets from harmful ones.

## What this means for post-training

A reward on validation gain from the original splits will not teach yacht physics, and on concrete it does not separate the formulas that extrapolate. Training that targets these gaps needs a reward computed on held-out ranges, so that extrapolation is what pays, and enough tasks with known laws that the model learns to apply physics rather than to recall a dataset. Heating load suggests the cheapest gain: prompts or supervised examples that turn knowledge Qwen states into features it writes.

## Limits

Each probe ran twice per task and each prompt 32 times, on three tasks. The building expression check does not test the temperature difference: one passing expression multiplied only the window term by `dT`. Claude wrote the rubrics and expression checks and graded the answers, for $0.10 in total. Qwen ran on the pinned Q4_K_M checkpoint with llama.cpp build 13056 on a local CPU, from commit `db30c9bf`.

## Reproduce

```bash
python -B -m competition.forecast_pilot.knowledge_study prepare --directory OUT
python -B -m competition.forecast_pilot.knowledge_study generate --directory OUT --model QWEN_GGUF --runtime LLAMA_SERVER
python -B -m competition.forecast_pilot.knowledge_study grade --directory OUT
python -B -m competition.forecast_pilot.knowledge_study evaluate --directory OUT --suite-cache SUITE --domain-cache DOMAIN \
  --suite-proposals competition/forecast_pilot/results/domain-suite/proposals.json \
  --domain-proposals competition/forecast_pilot/results/diverse-features/proposals.json \
  --frontier competition/forecast_pilot/results/feature-masking/frontier-trace.json --output OUT/sampling.json
```

Every reply, with its seed and token count, is in [replies](replies/).
