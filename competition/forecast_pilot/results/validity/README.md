# Paired Qwen formula experiment

Qwen produced one executable feature set in eight attempts on two new industries. The successful set came from a typed JSON prompt after one correction. Adding its two features raised retail forecast MSE from 0.77552 to 0.78169, a 0.80% increase. The starting Lasso also beat this proposal in the earlier validation period. [Frozen protocol](protocol.md) · [All proposals and controls](scorecard.json)

## What the model could express

| Formula format | Valid sets on first attempt | Valid sets after repair | Individually valid formulas on first attempt | Individually valid formulas on repair |
| --- | ---: | ---: | ---: | ---: |
| Original infix | 0/4 | 0/4 | 1/6 | 1/6 |
| Typed JSON with an example | 0/4 | 1/4 | 4/8 | 5/8 |

The synthetic probe and the historical design data agreed on all set-level decisions. Every formula reply parsed as JSON. The exploratory row-by-row audit found nine executable formula occurrences in rejected sets, each paired with an invalid feature. Counts include repeated formulas on repair. The model used the unsupported operation `log` in nine rows, and used `pow` in two typed rows. Other replies named diagnostic columns as if they were inputs. The frozen scorer retained the original sets. [Inference trace](generations.json) · [Row audit](formula_audit.json) · [Audit code](audit_formulas.py)

## Forecast error

Each entry is MSE for the next five sessions' log mean squared return, on the same 748 forecast dates from January 4, 2021 through December 21, 2023. Lower is better. An invalid set receives the starting forecast. The compact control chooses between two predeclared proposals on earlier validation data. The 34-column dictionary was rebuilt for this pilot. [Forecast evaluator](../../evaluation.py)

| Industry and inputs | Starting Lasso | Infix | Typed JSON | Two-feature classical control | Full dictionary | Selected index level alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Electronic equipment, returns | 0.58573 | 0.58573 | 0.58573 | 0.57983 | 0.56968 | — |
| Electronic equipment, returns + Cboe lookup | 0.58573 | 0.58573 | 0.58573 | 0.57983 | 0.56968 | 0.65061 |
| Retail, returns | 0.77552 | 0.77552 | 0.78169 | 0.80842 | 0.79469 | — |
| Retail, returns + Cboe lookup | 0.77552 | 0.77552 | 0.77552 | 0.80842 | 0.79469 | 0.84802 |

Qwen selected VIX from nine Cboe records for both industries. Each pair of formats shared that lookup. Adding the prior VIX level directly increased MSE by 11.08% for electronic equipment and 9.35% for retail. Adding its five-session change as a second column gave MSEs of 0.58702 and 0.83614. None of the four web-assisted proposals produced a usable set. This tests source discovery within one publisher. [Frozen catalog and requests](requests.json) · [Source snapshots](source_receipts.json)

## Importance and interpretation

Both accepted retail features had nonzero Lasso coefficients. Removing `logabs(mean(logabs(r),5))` and refitting improved earlier validation MSE by 0.69% of baseline MSE, but worsened development MSE by 0.47%. Removing `market-r` gave the opposite pattern. It worsened validation MSE by 0.17% and improved development MSE by 1.28%. Both features fell below the near-duplicate correlation threshold against every dictionary column. With two extra starting columns, adding the same pair increased development MSE by 1.20%. Only one set qualified across the four comparisons, leaving too little evidence to select an importance penalty. [Ablations and expanded starting models](scorecard.json)

A score-blind automated reviewer rated both rationales "partly matches." Qwen quoted the retail model's historical mean error accurately. The nested logarithm discards return signs and can fall as absolute returns rise. The market-minus-retail spread measures relative performance. Its interpretation as mispricing or a signal of tail risk requires separate evidence. Human ratings are open. [Blind packet](review_packet.json) · [Automated ratings](automated_ratings.json)

## Compute and interpretation of the pilot

The complete run used the untuned Qwen checkpoint and Halo's model loader on a Modal CPU with native bfloat16. It made two source calls and sixteen formula calls. The first allocation, using float32, completed one invalid proposal before we stopped it for throughput. Seven assignments were missing in that allocation. Both attempts used the frozen requests, and each has its own trace and scorecard. [Hardware decision](protocol.md) · [Interrupted trace](float32/generations.json) · [Interrupted scorecard](float32/scorecard.json)

A clean checkout in the official image reproduced all decisions and scorecards within an absolute difference of 9e-16. Ruff and 43 pilot tests passed, including 58 subtests. The 42 failures and setup errors in Halo's broader convention suite also occurred on the unchanged base. Modal posted about $0.38 for this experiment and $0.57 across the pilot against a $2 limit. All pilot jobs have stopped. The development period predates the model release, the source snapshots are retrospective, and 2024 onward remains reserved. [Verification](verification.json) · [Cumulative Modal usage](billing.json) · [Redacted coding sessions](coding-trajectories.tar.gz)

The next experiment should keep any valid feature fixed and ask Qwen to repair only its invalid sibling, naming the offending operator or input. Compare this with whole-set repair under the same call and token limits on fresh industries. This tests a failure observed here before spending on post-training or choosing reward weights.

The row audit can be replayed independently of the forecasts.

```bash
python -m competition.forecast_pilot.results.validity.audit_formulas competition/forecast_pilot/results/validity/generations.json /tmp/formula-audit.json
```
