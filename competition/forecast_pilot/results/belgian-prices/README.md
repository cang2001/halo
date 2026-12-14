# Can generated features improve Belgian day-ahead electricity price forecasts?

Three of five Codex-designed sets lowered mean squared error (MSE) over 8,760 hourly prices in 2014. The largest observed reduction was 0.93%. A 50% reduction would have required MSE of 28.19 or lower. The set chosen on 2013 validation increased test MSE by 1.65%. The experiment used a local CPU and incurred no Modal or model API charges. [Test scores](scorecard.json)

## Forecasts

We predicted all 24 Belgian auction prices for each delivery day. Every Lasso had the same public data, including previous Belgian and French clearing prices, French load and generation forecasts, and German wind and solar forecasts. Four consecutive validation quarters in 2013 favored a control with 415 raw inputs over a 24-input control. Each of the five alternatives added three formulas to the winning control. We froze the formulas before validation and pushed the final 24 hourly coefficient vectors for each model before opening 2014. [Formulas and rationale](features.json) · [Protocol](protocol.md) · [2013 selections](validation.json) · [Pre-test commit](https://github.com/cang2001/halo-private/commit/310b6d64fc05d6c216973495b67f5c63b2cfdd33)

Positive gain means lower MSE than the 415-input control. MSE is in (EUR/MWh)² and MAE in EUR/MWh. The intervals use 10,000 paired resamples of 28-day blocks. Only the ramp set was selected before the test. The other intervals describe individual comparisons and do not adjust for choosing the best of five. [Daily paired losses](daily.csv.gz)

| Forecast | 2014 MSE | MAE | MSE gain | 95% interval | Jan–Jun gain | Jul–Dec gain |
|---|---:|---:|---:|---:|---:|---:|
| 415-input Lasso control | 56.3846 | 5.5639 | 0.00% | — | — | — |
| Belgian price spikes | 55.8617 | 5.5079 | +0.93% | −0.19% to +2.35% | −0.07% | +2.10% |
| Belgian–French price spread | 56.2466 | 5.5513 | +0.24% | −0.15% to +0.69% | −0.26% | +0.84% |
| French load and generation balance | 56.2895 | 5.5616 | +0.17% | −0.07% to +0.44% | +0.13% | +0.22% |
| German renewable generation | 56.5860 | 5.5651 | −0.36% | −1.34% to +0.47% | −0.42% | −0.28% |
| Forecast ramps, chosen in 2013 | 57.3158 | 5.6313 | −1.65% | −3.81% to +0.42% | −1.60% | −1.71% |

The price-spike formulas used the distance between the previous day's Belgian price and its trailing 22-hour mean, the 22-hour standard deviation, and the price divided by its absolute value plus that deviation. Lasso kept at least one of these features for 20 of 24 delivery hours. It kept at least one ramp feature in all 24 models, despite the increase in test error. The French balance set was the only one to improve both halves. [Feature activity by hour](validation.json)

The three generic pairwise products of the operator forecasts all received zero weight in the final fits and reproduced the control's MSE. The 24-input Lasso scored 59.4860. Using the price for the same hour one week earlier scored 111.1444. The raw 415-input Lasso alone reduced MSE by 49.27% relative to that weekly forecast. [All comparator scores](scorecard.json)

## What the test establishes

An LLM can express features in the pilot grammar that lower annual error a little on this task. The best observed set lost ground in the first half, and every set's interval includes zero. The experiment supplies little evidence that validation can identify a transferable improvement, or that paying to post-train a smaller model on this market would produce a large gain. It measures five proposals in one market-year. The previous benchmark screen examined Belgium in 2015–16, and this year is now used for evaluation. [Earlier market screen](../benchmark-search/README.md)

The archive normalizes each day to 24 hourly slots. Timing follows the authors' convention that day-ahead operator forecasts for delivery day D were available on D−1. The source CSVs lack individual publication timestamps. The wide Lasso uses the authors' general model design with our inputs and earlier fitting dates. The authors' released forecasts for Belgium begin in 2015. [Benchmark paper](https://doi.org/10.1016/j.apenergy.2021.116983) · [Dataset and licensing record](https://zenodo.org/records/4624805) · [Files and checksums](sources.json)

An independent calculation reproduced all 7,370 checked scores and daily losses, including the paired intervals. Rebuilding all 192 hourly models from the original source columns and saved coefficients reproduced every forecast to within 6.4 × 10⁻¹⁴ EUR/MWh. Changing the current day's Belgian and French auction prices left that day's predictors unchanged. [Independent verification](verification.json)

## Replay

From the checkout, fit on 2012–13 and score the frozen models on 2014 in the same environment. The first call downloads and verifies the three public files. The second writes hourly forecasts, daily losses and the scorecard. Both run on a CPU.

```bash
python -m competition.forecast_pilot.belgian_prices design --cache /tmp/epf-belgium-data --output /tmp/epf-belgium-design && \
python -m competition.forecast_pilot.belgian_prices score --cache /tmp/epf-belgium-data --lock /tmp/epf-belgium-design/fit.json.gz --output /tmp/epf-belgium-score
```

To score without refitting, use the coefficients saved for the corresponding environment. The pre-test fit used Python 3.11.13, NumPy 2.3.3, pandas 2.3.3, SciPy 1.16.3 and scikit-learn 1.8.0 on an Arm Mac. A clean checkout reproduced that fit and the forecasts byte for byte. The command below uses the separately reproduced fit from the official Hopper 1.3.0 image on a local x86-64 CPU emulator. Both fits met the same standardized Lasso primal–dual gap tolerance of 10⁻⁶. [Original pre-test fit](fit.json.gz) · [Halo image fit](fit-halo.json.gz)

```bash
python -m competition.forecast_pilot.belgian_prices score --cache /tmp/epf-belgium-data --lock competition/forecast_pilot/results/belgian-prices/fit-halo.json.gz --output /tmp/epf-belgium-score
```

The checksum covers the training inputs down to their last bit. The two platforms read identical source files. Their CSV conversion differed by at most 3.64 × 10⁻¹² MW on the German renewable forecasts, and their trailing-window arithmetic also differed slightly. Each environment reproduced the same control, feature choice, penalty for every method, and test conclusions. The largest hourly forecast difference was below 2 × 10⁻¹¹ EUR/MWh. [Reproduction checks](replay-checks.json)

All 165 forecasting-pilot tests and the repository-wide Ruff check passed in the Halo image. The wider framework suite initially had 12 failures. Eleven passed when rerun with the public model configurations and default CPU thread settings. A GPT-OSS gradient check failed on both the pilot branch and the unmodified competition base. [Framework test results](replay-checks.json)
