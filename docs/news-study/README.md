# Why late injury inputs hurt Keras

**The largest loss came from retraining.** The original Keras moneyline model earned 10.30 simulated units on 1,086 later games. Adding six late injury changes reduced that to −5.61. We found a more promising way to use those updates, but neither model demonstrated a repeatable profit across all seasons.

## Replaying the 15.91-unit decline

We held the dates, prices, outcomes, five seeds and 2% minimum estimated return constant. In each step below we changed one part of the previous configuration. The raw zero vector represents no change since the afternoon report. It passes through the news-trained model's own normalization.

| Intervention | Picks | Net units | Change |
|---|---:|---:|---:|
| Original afternoon forecast | 51 | +10.30 | |
| Add six empty columns | 49 | +12.30 | +2.00 |
| Train on actual changes, mask them at prediction, retain the empty-column calibration | 78 | +2.29 | −10.01 |
| Use the news model's calibration, keep changes masked | 77 | −0.31 | −2.60 |
| Reveal the late changes at prediction | 78 | −5.61 | −5.30 |

The [replay](effects.csv) reproduced the previous afternoon, empty-column and actual forecasts. This is one ordered breakdown. A different ordering can move threshold crossings between steps.

- Retraining moved the home probability by 0.287 percentage points on average. It added 32 picks worth −9.96 units and removed three worth +0.05. Even on the [630 games with unchanged inputs](groups.csv), the finished model lost 9.61 units relative to the afternoon model. Shared network weights and the probability calibration can change every game's forecast.
- Switching the calibration dropped one +260 winner. Revealing the reports directly changed [nine decisions](flips.csv), adding five losses and dropping three losses and a +330 winner.
- The six inputs are sparse, related and weakly associated with what the market missed. Before 2025–26, each had an absolute correlation below 0.035 with the result minus the market probability. In the later games, 72 had a revision more than three training standard deviations from its mean. Only two of the nine direct flips occurred in those games. [Training support and extremes](support.csv) show why clipping alone is unlikely to fix the problem.

## What we tried

We reused the [paired report archive](../closing-study/README.md). Both models train on earlier seasons and predict the next one. There are 5,232 eligible games from 2021–22 through December 25, 2026. The first season supplies training data. The 1,039 games in 2022–23 provide the first forecasts, without a fitted Platt adjustment. The 999 and 1,027 games in the next two seasons informed model selection. Later figures cover 1,018 games in 2025–26 and 68 in the partial 2026–27 season. We have used these later seasons in past experiments. Changing seeds tests training sensitivity on the same games. Only future receipts can provide new evidence.

Each family tested four [hyperparameter settings](selection.json), five late feature designs and two probability adjustments. The plain version calibrates the ensemble mean. Damping first shrinks model corrections near extreme market probabilities. Calibration uses preceding out-of-fold predictions only.

- **Keras** varied width, dropout, regularization, learning rate and epochs. We tested replacement of the six afternoon report values, adding the six changes, replacing just 25% of each report value's revision, bounding revisions with a hyperbolic tangent, and fitting a separate regularized minutes and creation correction. The last approach preserves the original network on quiet games before calibration.
- **XGBoost** varied depth, rounds, sampling, learning rate and penalties. In addition to replacement and raw changes we tried a 50% update, a corresponding update to creation, depth and perimeter roles, and interactions among minutes at risk, market sensitivity and disagreement with the basketball simulation.
- **Controls** keep the same game sample, settings, input count and seeds. Extra inputs are set to zero. Protected versions switch back to the matched afternoon model on games without any revisions. The [five-seed comparison](evaluation.csv) also includes the average of the two selected families.

The [development results](development.csv) contain 40 candidates per family plus controls. We required at least 20 picks per development season and log loss within 0.002 of the market or better. The standard ranking maximizes the weaker season after deducting 1% of winning profits and removing the largest win. The robust ranking also requires ten picks per season at +400 or shorter and considers the worse of the capped and uncapped stress results. These rankings select candidates for study even if the best score is negative.

Five XGBoost candidates and zero Keras candidates finished positive in both development seasons at posted prices. **None of the 80 finished positive in both after applying the cap, payout cut and largest-win removal.** The [leave-one-seed-out results](stability.csv) also show that removing just one neural seed could reverse the sign of later profit.

## Can the results be repeated?

We retrained each selection with 20 seeds, divided into four groups of five. The pooled forecast averages all 20 members before calibration. The agreement rule keeps a pooled pick only when at least three separately calibrated groups also pick the same side. We repeated the entire comparison using the next 20 seeds with no change to the settings. These checks were added after the earlier five-seed results.

| Standard selection with agreement | 2022–23 | 2023–24 | 2024–25 | 2025–26 | Partial 2026–27 | Total picks |
|---|---:|---:|---:|---:|---:|---:|
| Keras, first 20 seeds | +0.30 | +4.20 | +3.35 | +1.40 | No picks | 160 |
| Keras, next 20 | +25.70 | −0.80 | +1.96 | +3.00 | No picks | 145 |
| XGBoost, first 20 seeds | −20.33 | +26.39 | +0.21 | +7.84 | No picks | 236 |
| XGBoost, next 20 | −19.59 | +28.47 | −7.39 | −1.76 | No picks | 242 |

The short Keras model used 24 and 8 hidden units, six epochs, 15% dropout, L2 of 0.03 and a learning rate of 0.0015. It bounded the six changes before training normalization. Its first run earned 9.25 units on 160 picks, a 5.78% return. Every completed season turned negative after removing its biggest win. The +400 cap and 1% haircut alone reduced the four-season result to −4.29. The repeat earned 29.86 units but lost in 2023–24. Neither run picked a game in the partial season.

The standard XGBoost model used depth three, half the injury update and damped probabilities. Only five and four picks qualified in the two later runs. Its afternoon controls earned more both times.

The robust Keras selection used 16 hidden units, bounded revisions and damping. Its 20-seed pooled result of +25.16 on the later games fell to +2.14 on repeat. The first run lost money in each of the three preceding seasons. See [both sets of seeds](repeat.csv) and their [matched controls](controls.csv).

For the standard Keras agreement rule, late inputs improved the later result over empty columns by +2.90 and +10.10 units. The corresponding 95% intervals were −14.00 to +25.60 and −3.00 to +30.30. The [paired comparisons](paired.csv) resample entire game dates 5,000 times with predictions fixed. They do not account for the model search or the uncertainty in executable prices.

**Recommendation.** Keep the existing paper trial fixed. Test bounded revisions and agreement on fresh timestamped quotes in a separate future cohort. Track whether the same book reconfirms a price and whether that price beats a later three-book consensus. Historical prices have no verified observation time. A simulated gain cannot establish that the offer was available after the update.

## Reproduce locally

From the repository root with the project's Python 3.11 environment, view the season heatmap without training.

```bash
env/bin/python scripts/news_report.py --bundled --show
```

To rerun both model families, the attribution and the seed repeats, use the full requirements. These commands run offline, write only under `Data/Backtests/` and leave the registered trial and default model artifacts alone.

```bash
env/bin/python -m src.forecast.news_diagnostics
env/bin/python -m src.forecast.news_study
env/bin/python -m src.forecast.news_stability
env/bin/python scripts/news_report.py --show
```

The first command writes per-game effects under `news-diagnostics/`. The other commands use `news-study/`. The repeat command requires the selection file generated by the preceding command. Omit `--show` to print the chart path without opening a browser. The chart shows per-period net units at one unit risked per pick. Its menu switches stress assumptions and its controls expand below the first table.
