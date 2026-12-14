# Forecasts with room for new features

Next-day equity variance has the clearest published example of a single useful interaction. German day-ahead electricity prices have the largest neural-model advantage among the five power markets we checked. Both tasks have public predictors and a strong regression baseline. On the earlier industry task, supplying log VIX and the market return separately left a 0.06% MSE advantage for the designed formula, with a 95% interval from −0.82% to +1.20%. [Industry pilot](../designed-features/README.md)

## Next-day realized variance

Bollerslev, Patton and Quaedvlieg forecast S&P 500 realized variance from daily, weekly and monthly variance. In their corrected Table 12, both regressions also receive the square root of realized quarticity, a measure of how noisy today's variance estimate is. The candidate adds its product with today's variance. The authors fit by ordinary least squares. When a forecast falls outside the range of the previous 1,000 observations, they replace it with the mean over those observations. [Model specification and forecast rule](https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf) · [Authors' corrected tables and replication data](https://public.econ.duke.edu/~ap172/code.html)

We replayed the two regressions on all 3,096 forecast dates from April 2001 through August 2013. With rolling 1,000-day fits and the range rule, the product lowered MSE by 13.27%. The rule replaced one baseline forecast and eight candidate forecasts. Without it, the product increased MSE by 17.73%. With expanding fits it increased MSE by 2.12%, and every prediction was within range. The sign of the rolling result depends on how the forecaster handles extreme predictions. [Replay and counts](evidence.json) · [Table 12 data and original MATLAB code](https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip)

We tested that published feature on a different instrument and period. After the SPY close, we predicted the next session's five-minute-based realized variance. The starting Lasso received today's variance, its 5- and 22-observation means, square-root quarticity and the strictly prior VIX close squared. Both arms received the same precomputed square root. The candidate added only the product. We selected penalties on 2017, refit through 2017, and scored the same 489 target dates in 2018–19. Dates with an unobserved next-session target were omitted using the Cboe calendar. [SPY realized measures](https://search.r-project.org/CRAN/refmans/highfrequency/html/SPYRM.html) · [Cboe historical data](https://www.cboe.com/tradable-products/vix/vix-historical-data)

| Fit policy | Active slopes, baseline and candidate | Relative MSE reduction | Paired 95% interval |
| --- | --- | ---: | ---: |
| At most four slopes in calibration and refit | 3 and 3 | 0.00% | 0.00% to 0.00% at this precision |
| Validation selects the penalty without the cap | 3 and 4 | +8.54% | +1.04% to +17.46% |

The capped Lasso set the interaction coefficient to zero. The unrestricted candidate used five slopes in calibration and four after refitting. Its MSE fell in both development years, by 7.98% in 2018 and 12.11% in 2019. This feature is a published reference for what a sparse model can learn from these inputs. For novel-feature evaluation, give the reference interaction to the baseline and hold back instruments and later periods. [Scorecard](evidence.json) · [Selection and interval rules](protocol.txt)

A second financial target is mean realized variance over the next five sessions. On the S&P 500 ETF, Patton and Sheppard split the last session's variance into the contributions from positive and negative intraday returns. Out-of-sample R² rose from 64.8% to 67.8%, equivalent to about 8.5% lower MSE on the same dates. A baseline supplied with both signed columns can already fit that published relationship. The public replication workbook for the first paper contains both signed measures for S&P 500 futures. [Patton and Sheppard, Table 6](https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf#page=13) · [Futures data](https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip)

## Day-ahead electricity prices

Lago and colleagues released hourly predictions for a Lasso autoregression with external predictors (LEAR) and a deep neural network (DNN). Both use historical prices, calendar information, and two operator forecasts available the day before delivery. The LEAR ensemble uses four calibration windows and selects from 247 columns. We re-scored both ensembles on each market's 17,472 common hours. Positive values mean a lower error for the DNN. [Benchmark and input timing](https://arxiv.org/abs/2008.08004) · [Authors' forecast files](https://github.com/jeslago/epftoolbox/tree/47d6e0629f65ebd19d3c12cb5689dbad0c2ea078/forecasts)

| Market | Relative MSE reduction | Relative MAE reduction |
| --- | ---: | ---: |
| Germany | +17.06% | +5.42% |
| PJM, US | +3.36% | +5.01% |
| Nord Pool | +2.55% | +3.13% |
| Belgium | +0.09% | +4.40% |
| France | −23.55% | +2.86% |

We tested one formula in Germany and Nord Pool. We kept the published LEAR forecast and fit a Lasso to its residuals. The control could use day-ahead load and renewable generation separately. The candidate could also use their product. Both fits retained two slopes. Germany's inputs cover Amprion load and wind plus solar generation across three grid operators. Nord Pool's inputs are load and wind. Each correction used 39 weeks to fit, 13 to select the penalty and the final 52 weeks to score. [Benchmark datasets](https://zenodo.org/records/4624805) · [Protocol](protocol.txt)

| Market | MSE reduction for product vs additive correction | Paired 95% interval | Product correction vs published LEAR |
| --- | ---: | ---: | ---: |
| Germany | +0.04% | −1.63% to +1.61% | +10.08% |
| Nord Pool | −0.29% | −0.70% to +0.47% | +2.22% |

The additive correction alone lowered Germany's MSE by 10.04%. The 17.06% gap in the full archive measures the difference between two fitted model classes. How much a few symbolic features can recover remains open. For a web-enabled price task, one candidate source is planned generator outages. Use each notice's version available before the auction and give its raw unavailable capacity to the control. Coverage of historical notice versions still needs verification for the chosen market and dates. [ENTSO-E outage publication rules](https://transparencyplatform.zendesk.com/hc/en-us/articles/16652173943828-Planned-Unavailability-Changes-in-Actual-Availability-of-Generation-Production-Units-15-1-A-15-1-B-15-1-C-15-1-D)

## Two transfer tasks

- **Wind power, 1–24 hours ahead.** At ten Australian farms, support-vector regression reduced mean farm RMSE from 16.511% to 16.076% of rated capacity compared with a neural network, a 2.63% relative reduction. Both models had eight variables from the same issued weather forecasts, and July–December 2013 was held out. To test feature generation, give the baseline a farm-specific power curve conditional on forecast speed and direction. One candidate is the squared difference in forecast speeds at 100 m and 10 m. Its incremental gain is unmeasured. The competition withheld farm locations, which limits site-specific internet lookup. [Point forecasts, sections 6–7 and Table 1](https://www.mdpi.com/1996-1073/13/15/3780) · [Organizer's weather and timing description](https://robjhyndman.com/papers/gefcom2014.pdf#page=11)
- **Hourly bike rentals.** On Washington, DC, data we predicted each day's counts at midnight. A four-week same-weekday/hour average supplied the seasonal forecast. The Lasso also had lagged counts, recent workday and weekend profiles, and yesterday's weather. Multiplying the difference between yesterday's and last week's same-hour counts by a known change-of-workday flag lowered MSE by 0.53% on 4,197 hours in July–December 2012 (95% interval −0.39% to +1.67%). The control used three slopes and the candidate used four. The retrospective forecast assumes that the operator could observe past counts and weather by midnight. [Fanaee-T and Gama's original study](https://doi.org/10.1007/s13748-013-0040-3) · [UCI data](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [Scorecard](evidence.json)

## Pilot design

Use the public volatility interaction as a check that proposals, forecast timing and scoring work together. Freeze the forecast-range rule for both arms and report sensitivity to it. Search for improvements over a baseline that already includes the interaction. Use Germany to test discovery of an external series and a new transformation. Score the baseline, the baseline plus the discovered series and ordinary transforms, and that same fit with the proposed formula. For each comparison give classical search and Qwen the same proposal budget and cap their active slopes. Report the realized counts and also measure an unrestricted fit.

The existing decoder names three financial inputs. For an energy task, map those slots to the task's observed or issued series and document their units and availability. The product of forecast load and generation then uses the existing multiplication operator. An internet lookup needs a separate source-selection step that records the publisher, issue time and data snapshot before formula generation. [Pilot grammar](../../diagnostic_grammar.py)

Select formulas on earlier development folds. Before using credits, we would look for a 3% same-input MSE reduction on two forward development folds with a paired interval above zero on their combined dates. Keep the screened dates out of the final evaluation. Hold out whole instruments or markets as well as time, and evaluate the frozen untuned and Halo-trained models on the same prompts. The figures here come from local CPU regressions and public model predictions. Qwen's performance on these tasks remains unmeasured.

## Replay

Run the commands from the checkout root. The script prints the scorecard with source hashes, selected slopes, and the dates or counts in each comparison. Intervals use 10,000 paired circular block draws. Each electricity and bike draw keeps all the hours from a sampled day together. The checked environment used NumPy 2.3.2, pandas 2.3.2 and scikit-learn 1.7.2. [Analysis script](check_benchmarks.py) · [Research records](coding-trajectories.tar.gz)

```bash
work=$(mktemp -d)
pin=47d6e0629f65ebd19d3c12cb5689dbad0c2ea078
for market in DE NP PJM BE FR; do
  curl -fsSL "https://raw.githubusercontent.com/jeslago/epftoolbox/$pin/forecasts/Forecasts_${market}_DNN_LEAR_ensembles.csv" -o "$work/$market.csv"
done
for market in DE NP; do
  curl -fsSL "https://zenodo.org/records/4624805/files/$market.csv" -o "$work/inputs_$market.csv"
done
curl -fsSL https://cran.r-universe.dev/highfrequency/data/SPYRM/csv -o "$work/spy.csv"
curl -fsSL https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv -o "$work/vix.csv"
curl -fsSL https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip -o "$work/corrected.zip"
curl -fsSL 'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' -o "$work/bikes.zip"
PYTHONPATH=. python competition/forecast_pilot/results/benchmark-search/check_benchmarks.py "$work"
```
