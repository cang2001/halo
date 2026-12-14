# LLM features against a strong classical ceiling

**No task passed for Codex or Qwen.** On all thirteen tasks validation kept a classical model over every Qwen feature set, and over every Codex set except on weekly CO₂, where Codex then raised test MSE by 1.4%. The more flexible classical models did not make a reliable ceiling either: validation chose a degree-6 polynomial for yacht, splines for bike and a neural network for airfoil, and each failed badly on held-out groups. At an equal budget of two sets of three formulas, a classical expression search matched Codex's yacht result to 0.3%. [Protocol](protocol.md) · [Scorecard](scorecard.json) · [Frozen choices](selection.json)

## Held-out MSE

Lower is better. The classical champion is the earlier screens' incumbent; the strong champion is chosen on validation from the earlier set, 30 new classical candidates and the expression search. Plans are each proposer's best feature set on validation, scored even where its policy kept the classical model. Qwen pools all of its prompts.

| Task | Classical champion | Strong champion | Codex plan | Qwen plan | Classical search plan |
|---|---:|---:|---:|---:|---:|
| Vehicle fuel economy | 7.274 | 7.430 (boosting) | 9.870 | 9.722 | 10.01 |
| Abalone ring count | 3.908 | 3.894 (kernel ridge) | 4.045 | 3.962 | 4.409 |
| Red wine quality | 0.3965 | 0.3831 (forest) | 0.3967 | 0.3968 | 0.3962 |
| Burned area | 2.106 | 2.106 (greedy Lasso) | 2.134 | 2.051 | 2.114 |
| Power plant output | 10.86 | 9.701 (boosting) | 17.88 | 17.86 | 17.73 |
| Yacht resistance | 2.150 | 5,703 (degree-6 polynomial) | 0.9437 | 2.196 | 0.9467 |
| Building heating load | 3.641 | 3.641 (greedy Lasso) | 3.488 | 16.90 | 16.90 |
| Appliance energy | 3,392 | 3,626 (forest) | 3,392 | 3,392 | 3,387 |
| 16:00 road traffic | 88,490 | 86,490 (search) | 82,820 | 81,100 | 86,490 |
| Weekly CO₂ | 0.1522 | 0.1522 (greedy Lasso) | 0.1543 | 0.1546 | 0.1572 |
| Airfoil noise | 4.986 | 7.328 (neural network) | 7.566 | 13.69 | 9.105 |
| Concrete strength | 37.51 | 30.45 (forest) | 45.09 | 46.45 | 50.80 |
| Bike rentals | 2,112 | 4,750 (splines) | 2,073 | 2,108 | 2,131 |

## What this shows

The primary rule found no task with room for LLM features. Each policy picks the strong champion or a proposer's feature set on validation. It kept the champion in 25 of 26 task-proposer pairs, so their held-out gain is zero by construction; the exception, Codex on CO₂, lost 1.4%.

Validation could not pick among flexible classical models. The strong champion beat the old incumbent on power output by 10.6% (familywise lower limit +3.7%) and on concrete by 18.8% (interval crossing zero). It lost on four tasks: appliance energy by 6.9%, airfoil by 47%, bike by 125%, and yacht by a factor of 2,650, where a degree-6 polynomial chosen on 4 validation hulls extrapolated wildly on 4 new ones. One small validation split is not enough to choose among about 30 flexible candidates.

The forced comparisons of Codex and Qwen plans with the strong champion, +100% on yacht and +56% on bike, measure these failures rather than an advantage of the features.

A classical search reproduces most of what the LLM formulas achieve. The search ranks powers, logarithms, roots, reciprocals and their pairwise products by training residual and keeps three.

On yacht, validation chose the fifth power of the Froude number over the prismatic coefficient, the sixth power over the beam-to-draft ratio and a buoyancy interaction, which scored 0.9467 against Codex's 0.9437. Codex's plan beat the search plan on 9 of 13 tasks, but familywise only on abalone (+8.3%, lower limit +2.8%) and building (+79.4%, lower limit +67.9%). On building the search chose the same failing set as Qwen, while Codex's plan was only 4.2% better than greedy Lasso, with an interval from −11.1% to +13.7%. Qwen's plan was worse than the search by 132% on yacht and 50% on airfoil.

The tasks where designed features helped most in earlier screens, yacht and traffic, show no advantage of LLM formulas over an automated classical search with the same budget. Gains from domain knowledge, if they exist on these data, are smaller than the noise of these test sets.

## Limits

These test partitions were scored once before for the earlier screens, with every proposal frozen beforehand; none of the new classical candidates had been fitted to a test row. Codex is the same proposer as before and could not be called again. Twenty-one spline or polynomial fits stopped with a convergence warning and were kept as fitted; bike's chosen spline model was one of them. Selection by a single validation split is the main weakness this study exposed; grouped cross-validation would be the fairer selector for a future screen.

## Reproduce

The official runs used the Halo Hopper 1.3.0 image on x86-64 CPU with networking disabled, from a clean archive of commit `2953c1e5`. Validation took 12.6 minutes under emulation on Apple silicon. Source files are listed with their SHA-256 in [source-sha256.txt](source-sha256.txt); put them under `suite/` and `domain/` in one cache directory.

```bash
python -B -m competition.forecast_pilot.ceiling_study validate \
  --suite-cache /data/suite --domain-cache /data/domain \
  --suite-proposals competition/forecast_pilot/results/domain-suite/proposals.json \
  --domain-proposals competition/forecast_pilot/results/diverse-features/proposals.json --output /out
python -B -m competition.forecast_pilot.ceiling_study test \
  --suite-cache /data/suite --domain-cache /data/domain \
  --selection competition/forecast_pilot/results/classical-ceiling/selection.json --output /out
```

Per-row test predictions for every locked candidate are in [predictions](predictions/).
