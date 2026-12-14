# LLM volatility features when forecasts must extrapolate

**No proposer passed in either split.** From calm to turbulent months, the Codex policy raised pooled MSE by 3.9% against the strong champion, and the Qwen and Claude policies kept the classical models. On 2024–26, which no earlier study scored, validation kept a classical model in every industry for every proposer. The forecast that held up best in both splits was a linear Lasso on standard trailing-return measures plus log VIX and the market return. [Protocol](protocol.md) · [Scorecard](scorecard.json) · [Frozen choices](selection.json)

## Pooled test MSE

The target is the log of the mean squared industry return over the next 22 sessions; lower is better. Each column pools six industries.

| Method | Calm to turbulent (5,010 forecasts, 44 months) | 2024–26 (4,002 forecasts, 32 months) |
|---|---:|---:|
| Lasso: HAR plus log VIX | 0.4774 | 0.3466 |
| Classical champion (best Lasso) | **0.4000** | **0.3233** |
| Strong champion (all classical candidates) | 0.8131 | 0.3255 |
| Classical search plan | 12.57 | 0.3430 |
| Codex plan | 0.4197 | 0.3239 |
| Qwen plan | 0.4619 | 0.3440 |
| Claude Opus 5.5 plan | 0.4765 | 0.3442 |
| Codex policy | 0.8450 | 0.3255 |
| Qwen and Claude policies | 0.8131 | 0.3255 |

In every industry of both splits the classical champion was the 36-column dictionary Lasso.

## Calm to turbulent

Flexible classical models failed when volatility rose beyond the training range. Validation chose kernel ridge for chemicals, steel and utilities, and on utilities its test MSE was 2.67 against 0.52 for the dictionary Lasso. The classical search wrote high powers of trailing variance and VIX; on utilities its plan scored 73.5. The strong champion therefore lost 103% to the classical champion (familywise lower limit −203%), the same failure the physics studies showed for single-split selection among flexible models.

The forced plan comparisons against the strong champion measure that failure: the Codex plan was 48.4% better (familywise lower limit +4.7%), and Qwen's 43.2%. Against HAR plus log VIX, Codex's plan was 12.1% better, with an interval from +0.6% to +20.6% and a familywise lower limit of −3.1%; Qwen's was 3.2% better and Claude's 0.2%. The Codex plan's pooled MSE of 0.4197 was 4.9% above the classical champion's 0.4000, a descriptive comparison outside the protocol. Where validation kept Codex's formulas, for aircraft, insurance and machinery, the dictionary Lasso scored lower on test in all three.

## 2024 to 2026

The forward test includes the August 2024 volatility spike and the April 2025 tariff selloff, when VIX closed above 52. Validation kept a classical model everywhere, so every policy equals the strong champion. The Codex plan beat HAR plus log VIX by 6.5% (familywise lower limit +2.1%) and the classical search by 5.6% (lower limit +1.5%), and matched the dictionary Lasso within 0.2% of pooled MSE. Qwen's and Claude's plans were within 0.7% of HAR plus log VIX: eleven of Claude's twelve replies were the log of VIX or of its five-day mean, which the baseline already carries.

## What this means

On these volatility targets no condition gave LLM formulas room over classical methods. The Codex formulas carry real information beyond log VIX, since they beat that control on the unseen period, but a Lasso over 36 ordinary trailing measures captures the same information. Unlike yacht resistance and concrete strength, volatility has no governing law whose shape a flexible model misses; the stylized facts the formulas encode, such as VIX and relative industry risk, are already linear in standard features. Extrapolation exposed weaknesses of flexible classical models, not an advantage of LLM knowledge.

## Limits

Six industries share one VIX series and one market, so their errors move together; the intervals resample whole months for that reason. Codex designed its formulas knowing that VIX had helped other industries in 2021–23, and 2022 months fall in the regime test. The models' training data may cover 2024–25 markets. One Claude reply put prose before its formula and counted as an empty set.

## Reproduce

The runs used macOS arm64 CPU (Python 3.13, NumPy 2.3.2, scikit-learn 1.7.2) from commit `d77c823f`, with the French and Cboe snapshots pinned by SHA-256 in [finance_regimes.py](../../finance_regimes.py). Validation took 4.5 minutes with six workers.

```bash
python -B -m competition.forecast_pilot.finance_regimes validate --cache CACHE \
  --frontier competition/forecast_pilot/results/finance-regimes/frontier-trace.json --output OUT
python -B -m competition.forecast_pilot.finance_regimes test --cache CACHE \
  --selection competition/forecast_pilot/results/finance-regimes/selection.json --output OUT
```

Per-forecast test predictions for every locked candidate are in [predictions](predictions/).
