# Feature generation on ten new tasks

Untuned **Qwen3-4B passed the practical threshold on 0 of 10 tasks** across 8,126 held-out observations. Validation kept the conventional predictor on seven tasks. Qwen features improved road traffic MSE by 8.35% and increased error on red wine and yacht resistance. The only gain above 50% came from two Codex-designed yacht features. We ran 40 Qwen generations on local CPU and spent $0 on Modal and White Circle. [Task summary](task-summary.csv) · [Full scorecard](scorecard.json)

| Task | Test rows / groups | Validation-selected baseline | Qwen MSE reduction | Codex MSE reduction |
|---|---:|---|---:|---:|
| Vehicle fuel economy | 77 / 61 | Boosted trees | Kept baseline | Kept baseline |
| Abalone ring count | 836 / 836 | Greedy Lasso | Kept baseline | Kept baseline |
| Red wine quality | 327 / 272 | Full-library Lasso | −0.07% | −0.06% |
| Full-load power plant output | 1,912 / 1,906 | Boosted trees | Kept baseline | Kept baseline |
| Sailing yacht resistance | 56 / 4 | Full-library Lasso | −2.13% | **+56.11%** |
| Building heating load | 192 / 3 | Greedy Lasso | Kept baseline | Kept baseline |
| Area burned per reported fire | 130 / 8 | Greedy Lasso | Kept baseline | Kept baseline |
| Next-interval appliance energy | 3,853 / 27 | Full-library Lasso | Kept baseline | Kept baseline |
| Next-hour road traffic at 16:00 | 273 / 40 | Greedy Lasso | **+8.35%** | Kept baseline |
| Next-week atmospheric CO₂ | 470 / 37 | Greedy Lasso | Kept baseline | −1.36% |

A positive number means lower MSE on the same test rows. "Kept baseline" means validation selected exactly the conventional predictor, giving identical predictions. The three forecast rows use future periods. The other rows test transfer to new input groups, including entire hulls, buildings and fire grid cells. The panels use different horizontal scales.

![Test MSE reduction and paired 99.5% intervals for Qwen and Codex across ten tasks](viability.png)

## Where the gains came from

For yacht resistance, two Codex features lowered full-library Lasso test MSE from 2.1501 to 0.9437. The features were F⁶ and F⁴ × Cₚ, where F is the Froude number (dimensionless speed) and Cₚ is the hull's prismatic coefficient. These features let a linear model fit a steep speed response and vary that response with hull shape. All four unseen hulls improved. The 99.5% bootstrap interval was +44.83% to +88.91%, conditional on these four hulls. Four consistent signs give a one-sided exact sign-test probability of 1/16. During source preparation one outcome from a fifth hull became visible. We excluded its 14 observations before fitting and preserved the original split assignments. [Frozen reference formulas](codex-proposals.json) · [Group verification](independent-checks.json)

Baseline choice changes the size of that result. Boosted trees scored worse than full-library Lasso on yacht validation and better on the test hulls, with test MSE 1.0479. The same Codex fit beat those trees by **9.94%**. Qwen's raw-input feature plan beat plain Lasso by **74.04%**, yet the generic library alone beat plain Lasso by **97.40%**. Adding Qwen to that library increased error by 2.13%. The yacht result supports testing whether a smaller model can learn to construct physically meaningful powers and interactions on independent designs. [Absolute errors and direct comparisons](scorecard.json)

For road traffic, Qwen proposed interactions between recent traffic and calendar variables. MSE fell from 88,495 to 81,103, with improvements in 23 of 40 weekly blocks. The 99.5% interval for the 8.35% gain ran from −9.35% to +25.43%. The selected Qwen fit also used the full generic library. Comparing it to that same library without its two formulas gives **+2.35%** with a 99.5% interval from −5.36% to +12.36%. [Traffic predictions](traffic-predictions.csv.gz) · [Paired intervals](scorecard.json)

The raw-input comparison also favored Qwen for vehicle fuel economy (+22.75%) and building heating load (+17.69%). Validation preferred boosted trees and greedy Lasso, respectively. Conventional test R² ranged from −0.056 on burned area to 0.994 on weekly CO₂. Predictability and the extra value of generated columns varied separately. [Per-task R², raw-input controls and group counts](task-summary.csv)

## How the comparison works

Qwen3-4B-Instruct-2507 proposes scalar features before fitting. The resulting predictor runs without an LLM call. Two generations per task use its description and two add training-only residual feedback. Each response gets three formula slots. The two prompts produced 55 and 58 legal formulas respectively out of 60 slots each. All three selected Qwen fits came from the task-description prompt. The source fields, scalar grammar and original predictors were fixed for this screen. Earlier studies tested external sources, kernel construction and raw-input edits. [External series](../README.md) · [Kernel construction](../beijing-kernels/README.md) · [Raw-input edits](../feature-edits/README.md)

Codex supplied two reference sets per task before validation, with the same cap of three formulas per set. The two proposers have different sampling budgets, so their results measure achievable gains under these particular conditions. Validation chose among raw Lasso, Lasso with up to three greedily selected transformations, full transformation-library Lasso, gradient-boosted trees and, for forecasts, persistence or seasonal predictions. Each proposal could augment either raw Lasso or the full library. We froze the choice for each task on the private branch before scoring its holdout. [Preregistered comparisons](protocol.md) · [Formula sets](proposals.json) · [Training diagnostics](diagnostics.json) · [Validation decisions](selection.json)

A task meets the practical threshold when a Qwen formula is active, held-out MSE falls by at least 10% versus the selected conventional incumbent, and the lower bound of its 99.5% paired interval exceeds zero. We use 10,000 whole-group bootstrap draws. The 99.5% level adjusts the ten primary comparisons to a nominal familywise 5% level. The reported uncertainty conditions on the observed groups and these frozen feature sets. Public benchmark tasks can be present in model pretraining.

These results favor a targeted replication before broad post-training. An independent physical-design dataset with more geometries would test whether these gains recur against both a polynomial model and boosted trees selected on validation. Reserving whole families of designs for evaluation would then let a post-training experiment measure transfer to Qwen. This screen contains no post-trained checkpoint.

## Data

The nine UCI datasets use CC BY 4.0. We derived splits and features from the released raw observations. The Mauna Loa sample uses the public-domain Keeling and Whorf series as distributed with statsmodels 0.14.5. The seven conditional prediction tasks and three rolling forecasts have different targets and units. Burned area is scored on log(1 + hectares). Heating load is simulated. The forecast lags assume the prior observation is available by the next issue time. Macro-level cross-task comparisons use relative MSE gains. [Grouped loaders](../../suite_data.py) · [Pinned UCI files and units](../../suite_static.py) · [Forecast periods, clocks and source hashes](../../suite_timeseries.py)

| Domain | Source |
|---|---|
| Vehicle fuel efficiency | Quinlan, 1993. [Auto MPG](https://doi.org/10.24432/C5859H) |
| Marine ecology | Nash, Sellers, Talbot, Cawthorn and Ford, 1994. [Abalone](https://doi.org/10.24432/C55C7W) |
| Food chemistry | Cortez, Cerdeira, Almeida, Matos and Reis, 2009. [Wine Quality, red wine](https://doi.org/10.24432/C56S3T) |
| Electric generation | Tfekci and Kaya, 2014. [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N) |
| Hydrodynamics | Gerritsma, Onnink and Versluis, 1981. [Yacht Hydrodynamics](https://doi.org/10.24432/C5XG7R) |
| Building design | Tsanas and Xifara, 2012. [Energy Efficiency](https://doi.org/10.24432/C51307) |
| Wildfire ecology | Cortez and Morais, 2007. [Forest Fires](https://doi.org/10.24432/C5D88D) |
| Household electricity | Candanedo, 2017. [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) |
| Road traffic | Hogue, 2019. [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B) |
| Atmospheric science | Keeling and Whorf. [Mauna Loa weekly atmospheric CO₂](https://www.statsmodels.org/stable/datasets/generated/co2.html) |

## Reproduce

From the repository root in the Halo Hopper 1.3.0 image, these commands reconstruct both selection and scoring. Source files are downloaded into the specified cache on first use and checked against the recorded hashes. All generation and evaluation for this study ran on local CPU. Modal and White Circle usage was zero.

```bash
study=competition/forecast_pilot/results/domain-suite
python -m competition.forecast_pilot.suite_evaluation validate \
  --cache /tmp/suite-data --proposals "$study/proposals.json" --output /tmp/suite-valid
python -m competition.forecast_pilot.suite_evaluation test \
  --cache /tmp/suite-data --selection /tmp/suite-valid/selection.json --output /tmp/suite-test
```

The table and figure were rendered separately in a local Python environment with pandas and Matplotlib. From the repository root, `MPLBACKEND=Agg python competition/forecast_pilot/results/domain-suite/render_results.py /tmp/suite-test /tmp/suite-report` recreates them from the test outputs.

To score the exact reported validation choices, pass the committed `selection.json` to the test command. Rebuild the training feedback with `python -m competition.forecast_pilot.suite_diagnostics --cache /tmp/suite-data --output /tmp/suite-diagnostics.json`. Each arm's requests specify the quantized Qwen model, llama.cpp revision and seed. The generation CLI can replay a bank from the original responses or sample again using the pinned GGUF file and server executable. [Generation CLI](../../suite_generation.py) · [Task-only trace](qwen/generations.json) · [Residual-conditioned trace](conditioned/generations.json) · [Replay checks](replay-checks.json)

The combined formula file preserves the two raw replies per prompt and both Codex reference proposals for every task.

```bash
for arm in qwen conditioned; do
  python -m competition.forecast_pilot.suite_generation bank \
    --requests "$study/$arm/requests.json" --generations "$study/$arm/generations.json" \
    --output "/tmp/$arm-bank.json" --audit-output "/tmp/$arm-audit.json"
done
python - <<'PY'
import json
from pathlib import Path

study = Path("competition/forecast_pilot/results/domain-suite")
reference = json.loads((study / "codex-proposals.json").read_text())
bank = {task: {"codex": sets} for task, sets in reference.items()}
for arm in ("qwen", "conditioned"):
    for task, sets in json.loads(Path(f"/tmp/{arm}-bank.json").read_text()).items():
        bank[task].update(sets)
Path("/tmp/suite-proposals.json").write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n")
PY
cmp /tmp/suite-proposals.json "$study/proposals.json"
```

The protocol, model inputs and validation choices are recorded in private commits `78956c4d`, `d2f1d9ee` and `5b9cea98`. Independent runs on Linux x86-64 and Apple arm64 chose the same policies and produced the same pass/fail decisions. A separate calculation reconstructed all source assignments and checked 198 method evaluations and 260 paired intervals from the archived predictions. In the Halo image, Ruff and all 267 forecast-pilot tests passed, including 216 subtests. The repository-wide conventions suite had 762 passes, four skips and one GPT-OSS routing failure also observed on the unmodified competition base. [Replay and software versions](replay-checks.json) · [Independent checks](independent-checks.json) · [Trajectory receipt](trajectory-receipt.json)
