# Do feature gains depend on knowing what the variables mean?

**For the frontier model, yes, on the two tasks where it helped; for Qwen, masking changed nothing.** Hiding the variable names and task description cost Claude Opus 5.5 64.2% of held-out MSE on yacht resistance (familywise lower limit +43.8%) and 82.6% on building heating load (lower limit +72.2%). Qwen's named and masked plans differed by less than 5% on every task, none of it significant: its formulas do not draw on what the variables mean. [Protocol](protocol.md) · [Scorecard](scorecard.json) · [Replies](frontier-trace.json)

## Held-out MSE

Each plan is the arm's best feature set on validation. Lower is better.

| Task | Strong champion | Qwen named | Qwen masked | Frontier named | Frontier masked |
|---|---:|---:|---:|---:|---:|
| Fuel economy | 7.383 | 9.722 | 9.808 | 9.808 | 9.808 |
| Abalone | 3.894 | 4.045 | 4.045 | 3.998 | 4.045 |
| Wine | 0.3831 | 0.3968 | 0.3965 | 0.3968 | 0.3969 |
| Burned area | 2.106 | 2.034 | 2.136 | 2.034 | 2.038 |
| Power output | 9.653 | 17.81 | 17.88 | 17.88 | 17.88 |
| Yacht | 5,703 | 2.196 | 2.165 | **0.8236** | 2.303 |
| Heating load | 3.641 | 16.90 | 16.90 | **2.936** | 16.90 |
| Appliance energy | 3,626 | 3,392 | 3,392 | 3,391 | 3,392 |
| Road traffic | 86,490 | 81,100 | 83,050 | 84,050 | 82,410 |
| Weekly CO₂ | 0.1522 | 0.1547 | 0.1545 | 0.1480 | 0.1544 |

## What this shows

On yacht the named frontier set is the steep growth of resistance with speed, `exp(16*froude)` and the eighth power of the Froude number, at 0.8236 against 0.9437 for Codex and 0.9467 for the ceiling study's classical search. Masked, the same model wrote generic shapes such as `sin(3.14159*x4)*x5` that recur across tasks. On heating load the named set uses glazing area times height and the glazing share of each orientation; validation kept it as the policy, which cut MSE by 19.3% against greedy Lasso, but the familywise lower limit was −6.5%, so it did not pass. On CO₂ the named set (2.8% better than the champion) also did not pass.

The frontier policy kept the classical champion on every other task, so no arm passed the ceiling rule against the strong champion. The forced plan comparisons with the strong champion on yacht (+100%) measure the degree-6 polynomial's failure, as in the ceiling study.

Read with the regime study: where LLM formulas help, as on yacht, the help comes from domain knowledge a strong model has and a 4B model does not use. That gap is what fine-tuning Qwen would have to close.

## Limits

The frontier arm is Claude Opus 5.5, not Codex, and ran two samples per prompt. The evaluation ran natively on macOS arm64 from commit `2feb2792`, so boosted-tree champions differ from the ceiling study's image run by under 1% (fuel economy 7.383 against 7.430, power 9.653 against 9.701). The test partitions are those of the earlier screens.

## Reproduce

```bash
python -B -m competition.forecast_pilot.masking_study evaluate --cache SUITE \
  --suite-proposals competition/forecast_pilot/results/domain-suite/proposals.json \
  --requests competition/forecast_pilot/results/feature-masking/qwen/requests.json \
  --generations competition/forecast_pilot/results/feature-masking/qwen/generations.json \
  --frontier competition/forecast_pilot/results/feature-masking/frontier-trace.json --output OUT
```

Per-task selections and predictions are in [scored](scored/).
