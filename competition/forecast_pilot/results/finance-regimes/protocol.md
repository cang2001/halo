# Do LLM volatility features help when forecasts must extrapolate?

On the physics tasks, LLM formulas beat classical models only when the test lay beyond the training range. This study asks the same question for one-month industry volatility. In the earlier screen, a Codex formula built on VIX came within 0.06% of a Lasso given log VIX and the market return as separate columns. Two splits force extrapolation: from calm to turbulent markets, and from 1990–2023 into 2024–26, a period no earlier study scored. [Earlier volatility screen](../designed-features/README.md) · [Physics regime study](../feature-regimes/README.md)

## Data and target

The study uses the earlier screen's six industries: aircraft, chemicals, insurance, machinery, steel and utilities. Returns are Ken French's daily value-weighted 49-industry portfolios, and VIX is Cboe's daily close, both from the snapshots the earlier study pinned by SHA-256. Both run through 30 September 2026. After the close of day t, each forecast predicts the log of the mean squared industry return over the next 22 sessions. The market is the equal-weight mean of the 49 industries, and VIX is the latest close dated strictly before day t. Origins start on 2 July 1990, once VIX and the dictionary's longest 126-session window exist.

## Splits

- **Regime:** origins whose labels end before 2024 are grouped by calendar month and ranked by mean VIX. The calmest 60% of months train, the next 20% validate and the most turbulent 20% test.
- **Forward:** training labels end before 2021, validation covers origins in 2021–23 whose labels end before 2024, and test covers every origin from 2 January 2024 whose label has matured.

In both splits a row is dropped when any origin within 22 sessions belongs to a different partition, so no two partitions share a label session. Before this protocol was written, the splits were built from dates and VIX alone. The regime test holds 835 aircraft origins in 44 months of 1990, 1998–2003, 2008–11, 2020 and 2022. Its mean VIX is 34.1, against 14.5 in training. The forward test holds 667 origins from January 2024 to August 2026, with mean VIX 17.6 and a maximum of 52.3 in April 2025.

## Candidates

Each industry and split selects on validation from the candidates below; all are fitted on training rows. Lasso candidates use the ceiling study's coordinate-descent path over penalty ratios from 1 to 0.0003.

| Family | Candidates |
|---|---|
| Classical Lasso | the three trailing log variances (HAR); HAR plus log VIX; HAR plus log VIX and the market return; the 34-column return dictionary plus log VIX and the market return |
| Strong classical | random forests, gradient boosting, neural networks and kernel ridge, the ceiling study's 21 settings, on the dictionary columns |
| Classical search | the ceiling study's expression search over the HAR columns, VIX, the market and industry returns: two sets of up to three formulas |
| Codex | the three frozen formulas of the earlier screen, as one set |
| Qwen | each industry's frozen greedy formula from untuned Qwen3-4B-Instruct-2507 |
| Frontier | two new replies from Claude Opus 5.5 to the exact messages Qwen received, one formula each |

Each formula set is fitted on top of HAR and on top of HAR plus log VIX and the market return; a formula that fails to evaluate is left out, and a reply outside the grammar is an empty set. The classical champion is the best classical Lasso on validation; the strong champion is the best of every classical candidate and the search. Each proposer's plan is its best set, and its policy chooses between that plan and the strong champion. The test stage refits every chosen candidate on training and validation rows.

## Decision

Losses are pooled over the six industries. Intervals resample whole calendar months, 10,000 paired draws, seed 20261209. The family is the two splits times the three proposers. A proposer passes a split when three things hold against the strong champion. Its policy keeps an active formula in at least one industry, it lowers pooled MSE by at least 10%, and the lower limit of its familywise interval exceeds zero. Secondary comparisons report each plan against the strong champion, the classical search and HAR plus log VIX.

## Disclosures

The earlier screen scored 2021–23 with these industries, and Codex designed its formulas knowing that VIX helped other industries then; 2022 months fall in the regime test. No forecast from 2024 onward had been scored. The language models' training data may cover 2024–25 markets. The proposals are generic formulas over trailing inputs, which limits that exposure without removing it. The frontier replies are collected after this protocol is committed and before any candidate is fitted.
