# Does formula format or model size explain the failures?

Enforcing the expression grammar raised valid formulas from 2 of 24 to 24 of 24 on identical prompts. Ordinary decoding produced valid JSON 23 times. The most common failure was how the model encoded the expression inside that JSON. A response such as `["mean","abs","sub","r","market",5]` names familiar operations but places them in a flat list where each operation needs its own nested array. All 48 replies ended at the model's end-of-sequence token. [Frozen protocol](protocol.md) · [Raw replies and token IDs](generations.json)

## Could the models compute a specified feature?

We described four features in words. The evaluator accepted mathematically equivalent formulas when their values and missing dates agreed on three synthetic paths. Ordinary decoding produced zero exact answers across the three checkpoints. Constrained decoding produced one. The original 8B model correctly computed the ten-session dispersion of the market-minus-industry spread ending two sessions earlier. The July 4B model computed the dispersion ending today. On another prompt it produced `abs(r-market)` and omitted the requested five-session average. One legal 8B expression subtracted an identical quantity from itself and failed the variation check. [Semantic tests and paired results](scorecard.json)

After scoring, we tested whether the ordinary replies contained correct ideas in another notation. We applied the same three readings to all twelve replies, preserving every operand, window and operation. Two computed the requested quantity on all three paths. The original 4B model had written the correct five-day mean absolute spread as the flat list above. The 8B model expressed the correct VIX log change as a tree with named fields. Three further replies had an unambiguous reading and computed the wrong quantity. The other seven had no complete reading under those rules. Both recovered ideas were lost when the models generated a fresh answer under the grammar. [Retrospective audit](encoding_audit.json) · [Audit code](audit_encodings.py)

## Could the models invent a useful feature?

The forecasting tasks crossed two industries, food products and transportation, with returns alone or returns plus VIX. Every ordinary-decoding forecast fell back to its starting Lasso. All 12 constrained proposals ran on historical data. The last column averages the percentage MSE reduction against each task's starting Lasso over the same 748 development dates in 2021–2023. Positive values mean lower error. [All forecasts, paired comparisons and classical controls](scorecard.json)

| Checkpoint | Legal expressions, ordinary → constrained | Exact translations, constrained (of 4) | Forecasts improving on Lasso, constrained (of 4) | Mean MSE reduction, constrained |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen3 4B | 0/8 → 8/8 | 0 | 2 | +0.181% |
| Original Qwen3 8B | 1/8 → 8/8 | 1 | 1 | −0.060% |
| July Qwen3 4B Instruct, the pilot model | 1/8 → 8/8 | 0 | 3 | +1.173% |

The July model generated the same formula for both VIX tasks, `logabs(r*r+lag(ext,10))`. It reduced food MSE by 0.86% and transportation MSE by 4.14%. Adding the available VIX level directly reduced MSE by 8.15% and 14.12%, respectively. The original 4B model used `ext/ext` on both VIX tasks, so its feature values ignored VIX movements. All constrained forecasts fell short of the full 34-column dictionary. One beat the classical one-feature control selected on earlier validation data. [Scores and source-use tests](scorecard.json) · [Public source snapshots](source_receipts.json)

Hard decoding improved executability on these prompts. Doubling the original model size produced one additional correct translation and slightly worse average forecast error. The July checkpoint also differs in instruction training. Each condition used one greedy reply per prompt, four translation tasks and four forecasting tasks on two industries. The comparison used one feature per proposal and a smaller expression language than the earlier pilot. It cannot isolate which change in prompting or training would improve performance on new tasks. Data from 2024 onward remain reserved.

The official Halo image reproduced the primary scorecard within 4e-15 and the separate encoding audit exactly. All 77 pilot and audit tests passed. The 24 failures and 19 errors in Halo's broader convention suite also occurred on the unchanged base. Modal posted about $0.19 for this experiment and $0.85 across the pilot against a $2 cap. [Verification record](verification.json) · [Billing](billing.json) · [Hardware allocations](allocations.json) · [Redacted agent traces](coding-trajectories.tar.gz)
