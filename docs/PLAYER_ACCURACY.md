# Player forecasting experiments

## Ensemble and margin backtest

**Neither family demonstrated consistent profitability.** The calibrated forecasts produced no moneyline signals at the existing 2% minimum expected return. The neural model selected using historical returns made a small gain that disappeared after removing one winner. The XGBoost alternative lost money in both test periods.

Run the [local comparison](../README.md#compare-xgboost-and-neural-forecasts-with-player-data) after preparing player history and official injury reports. The test set contains 975 games from 2025–26 and 69 from December 2026. These games were examined in previous experiments. The simulated returns use historical moneylines with unverified availability at decision time. The comparison reconciled five score or margin discrepancies against verified NBA logs in memory. One over/under classification changed. The earlier results below describe the original experiment.

### Moneyline results on 1,044 games

| Family | Version | Accuracy | Log loss | Bets | Net units | Units with +400 cap |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | Single model with impact | 70.88% | 0.561757 | 0 | 0 | 0 |
| XGBoost | Five models averaged | 70.88% | 0.561720 | 0 | 0 | 0 |
| XGBoost | Calibrated average | 70.69% | 0.561756 | 0 | 0 | 0 |
| XGBoost | Selected by prior returns | 70.69% | 0.566708 | 399 | −53.36 | −65.76 |
| Neural | Single model with impact | 71.07% | 0.561760 | 13 | +3.30 | −5.00 |
| Neural | Five models averaged | 70.88% | 0.561922 | 0 | 0 | 0 |
| Neural | Calibrated average | 70.79% | 0.561945 | 0 | 0 | 0 |
| Neural | Selected by prior returns | 71.26% | 0.562704 | 37 | +2.07 | −0.43 |

The comparison uses a one-unit stake per qualifying moneyline. The trial labeled `return_trial` is an offline diagnostic. For each family it ranks the 2024–25 five-member averages by the lower endpoint of a date-resampled 95% ROI interval after a +400 cap and 1% reduction in winning profits. It requires 25 bets and at least 10 active dates. All qualifying lower endpoints were negative. The highest-ranked settings were `xgb-8` and `nn-n32x12`. We calibrated these alternatives on earlier predictions and graded both uncapped and capped returns. The CLI uses the probability-selected `xgb-3` and `nn-n24x8` ensembles.

All 37 neural trial bets came from the first test period. Its 12 wins returned +5.59% ROI, with a 95% interval from −43.66% to +61.20%. Removing the largest win left −2.33 units. With the +400 cap and payout reduction, 29 bets lost 0.62 units. Omitting each ensemble member in turn and recalibrating yielded uncapped returns from −8.86 to +9.13 units. The corresponding XGBoost runs all lost money. These tests measure sensitivity on the same games and provide no independent new sample.

### What the models use

- **Player impact.** Regress estimated points per 100 possessions on player minutes across both teams, with regularization, a three-year history and a 270-day half-life. Weekly fits use games through the previous Sunday. Earlier daily rotations project the scoring and defensive contributions of each team. Moneylines and margins use team differences. Totals use sums. Whole-game minutes cannot resolve individual lineup stints.
- **Movement.** Compare the earliest qualifying quote with the most recent valid pregame quote for the same book, game, scheduled tip and market. Take medians across books separately for moneyline probability, home handicap and total. Book counts distinguish unchanged quotes from missing observations. No covered game had usable paired observations at the historical cutoff. The models excluded those constant columns. Untimed open/close summaries cannot establish when an offer was actionable.
- **Averaging and calibration.** Each classification ensemble averages five probabilities, beginning with seed 42 for XGBoost or 417 for Keras. A regularized logistic model adjusts the intercept and slope of the average log odds toward observed outcomes. The penalty of 500 shrinks the adjustment toward identity. The initial calibration uses 2024–25 forecasts fitted on 2023–24. The 2024–25 season also informed hyperparameter selection. Each subsequent test season only uses calibration examples from earlier seasons. Calibration slightly worsened moneyline log loss in both families. The calibrated totals forecasts qualified for no bets among 69 games with actual payout pairs.
- **Direct margin.** Five regressors learn home minus away points using squared error, with a starting estimate of 12 times the inverse normal CDF of the no-vig home probability. Earlier out-of-fold errors estimate cover and push probabilities. No future residuals enter a spread decision.

| Margin model | Mean absolute error | RMSE | Correct side of archived spread |
|---|---:|---:|---:|
| XGBoost | 10.820 points | 13.885 | 50.14% |
| Neural | 10.820 points | 13.880 | 49.95% |

The archived spread had a mean absolute error of 10.777 points. We graded direction on 1,039 non-push lines. None of the games had a verified contemporaneous spread with both payout prices and a matching moneyline, so spread ROI is unknown. The models and paper controls remain experimental.

## Player and injury model comparison

**The full neural model made a simulated profit in one run, but changing the training seed reversed the result.** Both model families remain experimental. The [training and prediction commands](../README.md#compare-xgboost-and-neural-forecasts-with-player-data) use the standard local player database.

Each family starts with the team and market features used by the standard forecast. The second fit adds 13 measures of rotation continuity, workload, production, shooting, form and changes in offensive roles. Raw player plus/minus is excluded because some earlier box scores failed reconciliation. The third adds six measures of minutes lost to absences and uncertain statuses, the largest individual loss, and projected shifts in creation, depth and three-point opportunities. Moneylines use team differences and a no-vig logit offset. Totals use combined exposures and exclude pushes.

We used 934 covered games in 2023–24 for initial fitting and 979 in 2024–25 for validation. Each task ranked eight XGBoost settings and six Keras settings by mean validation log loss across the base and full fits. We fixed the same settings across feature sets within a family. Both tasks selected `xgb-3` and `nn-n24x8`. Each October we refit on earlier dates, evaluating 975 games in 2025–26 and 69 in the partial 2026–27 block through December 23. These games have been studied before. Historical report publication times are available, but live receipt and executable pregame prices cannot be verified retrospectively.

| Family | Inputs | Winner accuracy | Moneyline log loss | Paper bets | Net units | Totals accuracy |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | Team and market | 70.88% | 0.561674 | 0 | 0 | 48.56% |
| XGBoost | Add players | 71.07% | 0.561621 | 0 | 0 | 48.37% |
| XGBoost | Add players and reports | 70.79% | 0.561710 | 0 | 0 | 50.57% |
| Neural | Team and market | 70.88% | 0.562189 | 35 | +1.09 | 47.13% |
| Neural | Add players | 71.17% | 0.561481 | 1 | −1.00 | 47.80% |
| Neural | Add players and reports | 71.07% | 0.561620 | 17 | +10.44 | 48.75% |

The primary simulation risks one unit at a minimum expected return of 2%. All 17 neural selections with reports were away underdogs. Six won. The first block earned 11.44 units and the second lost one unit on one bet. Maximum drawdown was five units. The 95% interval from 5,000 resamples of active game dates ranged from −42.71% to +179.67% ROI. Excluding the largest win left +4.54 units. Applying the earlier study's +400 price cap left +2.14 units versus +4.59 for the neural baseline. Only 69 games had usable two-sided totals payouts. No totals forecast qualified.

### Sensitivity to neural initialization

The same architecture and decision rule produced these moneyline returns in units. Seed 417 is the existing default. The other runs check stability and do not change the saved model.

| Seed | Team and market | Add players | Add players and reports | Full model bets |
|---|---:|---:|---:|---:|
| 417 | +1.09 | −1.00 | +10.44 | 17 |
| 418 | +5.59 | −6.51 | −28.02 | 44 |
| 419 | −2.20 | −1.00 | 0 | 0 |
| 420 | +8.96 | −3.10 | −10.15 | 46 |
| 421 | −0.77 | −10.51 | −5.50 | 19 |

The default seed's gain depends on a few high payouts and does not establish a repeatable edge. A prospective test with timestamped prices and observed reports is still needed.

## Evaluation plan fixed before scoring

The primary comparison adds all new historical features to the previous ridge models with their existing penalties (2,000 moneyline and 5,000 total). Measure mean log loss first, then winner accuracy, Brier score and calibration. Also run the previously selected XGBoost and Keras settings with and without the same new features. Compare each method to its own baseline on identical rows and dates. Estimate paired 95% intervals by resampling whole game dates with predictions fixed. Keep every comparison visible. Exclude pushes from binary totals forecasts.

Fit only on games before October 1 of each evaluation block, scoring the next twelve months or the available portion. Use blocks beginning in 2021–24 for development and 2025–26 for later comparisons. The available games stop December 25, 2026. These games were reviewed during earlier model development. All later results remain exploratory.

Measure each new feature family separately by adding one group to the prior ridge inputs. For moneylines, also measure how much the player and possession inputs add to team-only forecasts with no market data. Drop all market-derived variables including possession vs market gaps in this comparison.

Run the afternoon injury report experiment separately. Score only games with both teams covered, usable prior rotations, an unambiguous scheduled tip and at least 30 minutes from a fixed 4:45 pm Eastern cutoff until that tip. Mix no unknown injury records into the supposedly covered cohort. Use a paired market-offset logistic fit with and without the report adjustments, with a fixed ridge penalty of 500. Assess forecasted player minutes separately against actual minutes, including zeros for absences and missed new entrants. Keep actual participation out of the inputs.

## What we built and why

### Player impact and depth

[Joseph Sill's regularized adjusted plus-minus paper](https://supermariogiacomazzo.github.io/STOR538_WEBSITE/Articles/Basketball/Basketball_Sill.pdf) motivates shrinking estimates for teammates who share minutes. We have whole-game minutes, so the implementation is an approximation. It cannot distinguish individual substitution stints, garbage time, system effects or changes in coaching.

Each historical game contributes a signed exposure vector with five full-game slots per side and an overtime-adjusted margin. A weekly sparse ridge fit estimates an unpenalized home intercept and player effects using the previous three years, a 270-day half-life and penalty 40. Daily projections use a team's last three normalized rotations. The comparison window contains up to ten older games. The new inputs track projection coverage, support, expected margin, changes in expected impact, rotation depth outside the projected top five and dependence on a top-five player relative to bench quality. A confirmed earlier appearance elsewhere removes that player from the old team. Rounded-zero minutes can establish affiliation without creating playing time.

### Changes in role and form

We tested whether the players currently consuming the most possessions perform differently from their own historical levels. Recent estimates use up to six appearances within 30 days of the player's latest appearance. A disjoint longer history and fixed shrinkage stabilize scoring per shot opportunity, assists minus turnovers per 36 minutes and three-point attempt share. Changes in who finishes possessions and concentration of offensive opportunities compare five games with the prior five to ten. Form inputs use differences between teams for sides and combined levels for totals. Team and individual histories update only after that date's slate.

### Opponents, pace and scoring

The [NBA glossary](https://www.nba.com/stats/help/glossary) provides the possession framework. [Ken Pomeroy's ratings discussion](https://kenpom.com/blog/ratings-methodology-update/) inspired additive opponent adjustments. Here the league scoring environment, pace and home effect drift using earlier NBA results. Slow and fast team updates track points scored and prevented per 100 possessions and regulation pace. The model receives both levels and recent changes, plus two estimates relative to the market. Possessions are estimated using field goal attempts, free throws, offensive rebounds and player turnovers. Team-only turnovers are missing. Total projections cover regulation while final scores can include overtime.

### Reported availability and replacement minutes

[Dunks & Threes](https://dunksandthrees.com/about/epm) explains the role of expected minutes in player projections. The existing repository's NBA adapter now supports a separate historical download script with two filename conventions. It retains official PDF bytes, their hashes, actual retrieval times and publication times. A layout-specific correction handles wrapped reasons while continuing to reject ambiguous rows.

- Match official 4:30 pm Eastern reports to the local UTC schedule by date and franchise. Reject early or ambiguous tips, late publications, teams without entries, unknown statuses and ambiguous normalized names. Link players using only prior team appearances. An unmatched report entry contributes no minute adjustment. An unlisted player keeps the baseline projection. Neither case confirms health.
- Base projections weight the most recent three team games at 70% and up to ten at 30%, requiring five prior games. Apply scenario weights of 0, 0.25, 0.50, 0.90 or 1 for out, doubtful, questionable, probable or available. These are fixed assumptions. Reallocate minutes proportionally up to individual caps. Measure lost minutes, the largest individual loss, changes in creation and three-point volume, and minutes shifting to depth players.
- A separate depth-three XGBoost model learns corrections to the report rule from earlier seasons. Inputs include the prior minute distribution, recent load, status weight and team minutes ruled out. Assign listed-out players zero minutes and constrain the team to 240 minutes with a 48-minute maximum. Evaluate normalized actual minutes over the union of projected and actual players. Unexpected entrants count at a prediction of zero.
- To test whether learned minutes also help game forecasts, generate 2024–25 minutes from 2023–24, then refit each October. Aggregate changes against baseline minutes with prior production rates. Compare equal-penalty logistic models on identical dates. A team without a verified target box still receives a prediction but cannot supply a minute training target.

[Research on NBA absences and betting lines](https://www.sciencedirect.com/science/article/pii/S1544612315000227) found information about missing players incorporated by closing time in its historical spread sample. This motivates separating the experiments with and without market inputs. Our prices lack reliable publication timestamps. We cannot tell whether the archived market had already reacted to a particular report. No live receipt, executable price or profit inference follows from this retrospective evaluation.

## Historical model results

The 393,357 player observations and 18,516 verified games from the [previous study](MONEYLINE_STUDY.md) provide histories including unpriced games. The eligible game archive contains 17,854 rows. All six later baseline prediction vectors matched the original saved forecasts on the same game keys and labels. Development contained 5,153 moneylines and 5,109 non-push totals. The later set contains 1,306 games from 2025–26 plus 74 from December 2026. Lower log loss is better. Values in each pair run from baseline to expanded model.

| Later comparison | Accuracy | Log loss |
|---|---:|---:|
| Moneyline ridge, 47 to 66 inputs | 69.06% → 69.35% | 0.578697 → 0.579028 |
| Moneyline XGBoost | 68.91% → 69.06% | 0.579742 → 0.580167 |
| Moneyline neural network | 68.77% → 68.84% | 0.578839 → 0.579013 |
| Totals ridge, 39 to 52 inputs | 49.42% → 50.29% | 0.693655 → 0.693991 |
| Totals XGBoost | 50.51% → 49.86% | 0.692808 → 0.693537 |
| Totals neural network | 47.97% → 48.62% | 0.694051 → 0.693854 |
| Team-only ridge with no odds | 68.33% → 68.48% | 0.606410 → 0.596948 |

The primary expanded moneyline model picked four more winners, while log loss worsened by 0.000331. Its paired improvement interval was −0.001078 to +0.000403. Without odds, the full historical additions lowered log loss by 0.009461 (95% paired interval +0.002277 to +0.016652). Adding only possession features to the team model delivered 68.91% accuracy and 0.598217 loss. Player impact alone improved loss to 0.599691 but reduced accuracy to 66.96%. These are distinct objectives.

An exploratory second pass kept groups with positive pooled log loss gains in prior development folds. The 2025 and 2026 selections both use only development results. Impact coverage, bench and replacement, and possession ratings lifted moneyline accuracy from 69.06% to 69.20% and lowered loss to 0.578362. Its gain interval spans −0.000186 to +0.000864. The no-vig price alone scored 0.578248. The same selection procedure hurt totals. A separate sensitivity check removed two raw plus-minus terms after 253 team totals failed to match five times the final margin. Moneyline loss improved from 0.579028 to 0.578840. The baseline remains intact.

## Availability results

The importer recovered 508 of 527 scheduled afternoon reports from October 2023 through December 2026, totaling 41,756 player status entries. Fifteen dates had unrecognized rows, three missed the publication window and one was unavailable. Strict cutoff, matchup, team and history checks left 2,957 eligible games on 423 dates. The 33,133 entries attached to those team pairs included 20,228 matches to players with projected minutes. Long-term absences, new arrivals and names that did not match could have no direct adjustment. Partial days and early games make this a selected sample.

There were 1,044 later games with pre-tip reports, including 69 from December 2026. For one of the 1,044 games the minute evaluation lacked a verified rotation. Across 2,086 team projections and 32,120 player-games, the mean absolute error decreased from **6.51 minutes** with recent rotations to **5.44** with listed statuses and **4.90** with the XGBoost correction. That is a 24.7% reduction against recent rotations. The target is a player's share of 240 regulation minutes, including zero for a previously projected player who did not appear.

| Report experiment | Winner accuracy | Moneyline log loss | Total accuracy | Totals log loss |
|---|---:|---:|---:|---:|
| Team and market baseline | 70.69% | 0.562768 | 50.38% | 0.693135 |
| All report inputs | 70.79% | 0.562988 | 50.57% | 0.692100 |
| Lost minutes only | 70.69% | 0.563202 | 51.92% | 0.691967 |
| Replacement roles only | 70.69% | 0.562459 | 49.23% | 0.693280 |
| Market or 50/50 | 70.79% | 0.561586 | 49.04% | 0.693147 |

The baseline uses the ten standard moneyline or six total inputs. Lost minutes delivered 16 more correct totals, with a paired accuracy gain interval from −1.43 to +4.41 percentage points. Its loss gain interval also crosses zero. The exploratory forecast using learned minutes needs an extra year of warm-up. Against its own shorter-training baseline it worsened moneyline loss from 0.562973 to 0.563255 and totals loss from 0.694725 to 0.694848. Improved individual forecasts can still duplicate information already in the market.

## Decisions and further tests

Keep the existing game models in place. Retain the minutes estimator for research, test lost minutes separately on new totals, and prioritize synchronized price and report snapshots. Before testing another season, freeze the comparison on dates where both sides of the same total, exact line, book and time are available. A closing quote or a missing price cannot establish a payout at the afternoon cutoff.

Further player experiments need better inputs. First, use stable roster IDs and timestamped transactions to include newcomers and players returning after long injuries. Compare the affected player-games with the current unmatched group. Second, collect actual substitution stints to distinguish player effects from team rotations, then test on held-out teams and trades. Third, use shot-location and defender tracking to separate shot selection from conversion variance. Each candidate should beat its comparable baseline on future dates before being combined with others. Availability and price collection remain opt-in.

## Reproduce the results

Use the full Python 3.11 environment from [the baseline study](MONEYLINE_STUDY.md#reproduce-locally). Its player archive, the pregame and odds databases and the repository UTC schedules are required. The historical PDF import is separate from the live collector. It requests only scheduled dates, skips cached successes, and returns a nonzero exit status on partial coverage. Review the per-date JSON lines. Keep failed dates unknown. Rerunning skips archived reports. The NBA may revise or remove old files.

```bash
python scripts/backfill_injury_reports.py --start 2023-10-01 --end 2026-12-25
python scripts/player_accuracy.py
python scripts/report_accuracy.py
python scripts/accuracy_heatmap.py --show
python -m unittest discover -s Tests -v
```

Only the first command accesses the network. Omit `--show` on a headless machine. The CLI writes local results under `Data/Backtests/deep-dive/`. The heat map uses `accuracy.csv`, `report-accuracy.csv`, `minutes-accuracy.csv` and `minute-errors.csv`. The group manifests, game-level probabilities and `report-coverage.csv` support independent checks. Each later comparison resamples whole game dates 3,000 times. Intervals exclude retraining, multiple comparisons and selection uncertainty. The latest sample is small and the retained inputs are experimental. No production bundle or scheduled job is changed.
