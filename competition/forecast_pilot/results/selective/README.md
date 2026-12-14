# Selective formula repair

Qwen repaired five of nine invalid formulas and preserved all five initially valid formulas, including their names and rationales. Four complete proposals passed, up from one when Qwen rewrote the whole proposal. Each of the five successful repairs increased development forecast error compared with keeping the initially valid formulas from that draft. [Frozen protocol](protocol.md) · [Raw Qwen replies](generations.json) · [Paired scorecard](scorecard.json)

## Forecasts on the same eight drafts

Each proposal predicts five-session log realized variance for electronic equipment or retail. Both industries use the same 748 forecast dates from 2021 through 2023. The last column averages each assignment's percentage reduction in mean squared error (MSE) against its starting Lasso. Positive values mean lower error. A proposal with no accepted features receives its starting forecast. [Per-assignment errors, controls and ablations](scorecard.json)

| Repair and acceptance rule | Proposals contributing features | Mean MSE reduction |
| --- | ---: | ---: |
| Whole rewrite, require every formula to pass | 1/8 | −0.100% |
| Selective repair, require every formula to pass | 4/8 | +0.054% |
| Whole rewrite, keep each passing formula | 5/8 | +0.196% |
| Selective repair, keep each passing formula | 7/8 | −0.248% |
| Keep initially valid formulas, skip repair | 5/8 | +0.356% |

Three of four typed JSON proposals and one of four infix proposals passed in full after selective repair. All eight model replies followed the slot-edit schema. Four expressions still failed because they referenced unavailable inputs, used an unsupported logarithm or called an operator with the wrong number of arguments. When each passing formula was retained, the new repairs raised MSE in five assignments and left it unchanged in three. [Slot-level decisions](scorecard.json)

The largest gain came from an existing electronic-equipment feature, `logabs(lag(ext,1))`, using the previously selected Cboe VIX series. That feature alone reduced MSE from 0.58573 to 0.56065 (4.28%). Adding Qwen's repaired five-session market-minus-industry spread raised MSE to 0.56134. The same VIX expression increased retail MSE by 1.55%. [External data receipts](source_receipts.json) · [Source and Lasso controls](scorecard.json)

## Formula meaning and importance

All ten retained feature instances received nonzero Lasso coefficients and fell below the near-duplicate threshold against the 34-column dictionary. A score-blind automated review judged three rationales to match their expressions, five to match partly and two to disagree. One repair described five-day variance while its formula took the log magnitude of a mean signed spread. Opposite spreads can cancel in the mean. The five successful repairs provide too little evidence to select an importance weight. [Anonymous review packet](review_packet.json) · [Automated ratings](automated_ratings.json)

The automated review called the dispersion of five market returns a sample standard deviation. The evaluator uses population standard deviation (`ddof=0`) for both `std` and `zscore`. At a fixed window length, the two conventions give the same ordering used in that rating. [Formula evaluator](../../sources.py)

We reused the original first drafts, source selections and development period, then made eight new calls to the untuned Qwen checkpoint. Selective repair also changed the specificity of the validator feedback and the reply schema. This comparison measures their combined effect on two industries. Data from 2024 onward remain reserved. [Frozen inputs and replay commands](protocol.md)

The eight calls used 328 output tokens on one native bfloat16 Modal CPU. Three other CPUs exited at the hardware check before loading weights. A clean replay in the official Halo image reproduced every decision and all 1,410 numerical entries within an absolute difference of 2e-14. Ruff and all 57 pilot tests passed. The 24 failures and 19 setup errors in the broader Halo convention suite also occurred on the unchanged base. Modal posted $0.08864 for this rerun and its checks, bringing cumulative pilot usage to $0.66304 against the $2 limit. All pilot jobs stopped. [Hardware checks](allocations.json) · [Replay verification](verification.json) · [Billing](billing.json) · [Redacted agent traces](coding-trajectories.tar.gz)
