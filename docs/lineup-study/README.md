# What happened to the lineup bets?

**No model demonstrated consistent profit.** Replacing five raw lineup ratings with two injury-adjusted measures improved both model families in a retrospective comparison. Across the three completed seasons, the adjusted XGBoost model showed small gains in two seasons and a larger gain in the third. It lost its only bet in the current partial season. Its first two profitable seasons both became losses when we removed each season's largest win.

## Where the returns went

We compared the original market-error models on the same 1,149 games. Positive numbers are net simulated units at one unit risked per bet. The first column removes the lineup block entirely. The second column keeps five empty inputs. This isolates the effect of changing input count from the effect of giving the model the actual lineup values.

| Model | No lineup block | Five zeros | Five raw ratings | Change from zeros to ratings |
|---|---:|---:|---:|---:|
| XGBoost | +36.80 | +18.90 | −14.90 | −33.80 |
| Keras | −1.09 | −2.79 | −17.05 | −14.26 |

- **Overlapping information.** In the 4,369 earlier games, lineup offense and defense correlated 0.967 and 0.959 with existing player-impact estimates. Lineup net correlated 0.955 with team net. All five [raw feature correlations](signals.csv) with the home result minus the no-vig market probability were smaller than 0.027 in magnitude. Each changed sign across seasons. These are associations and cannot establish that all possible lineup measures are unhelpful.
- **Input count changes the fit.** XGBoost samples 65% of columns per tree. Adding five zeros changed 15 selections. Using all columns eliminated the difference between absent and zeroed inputs, but the actual lineup features still reduced returns from +27.05 units to break-even. Changing input width also changes Keras initialization. The five empty inputs changed two neural picks.
- **Small probability changes moved expensive bets.** Compared with no lineups, the raw features moved the average absolute home probability by 0.300 percentage points for XGBoost and 0.243 for Keras. XGBoost dropped 28 bets worth +44.70 units and added seven losses. Keras dropped 12 worth +7.86 and added 15 worth −8.10. All 28 raw XGBoost picks and all 71 raw neural picks were underdogs. Prices above +400 accounted for 34.60 units of the 51.70-unit XGBoost decline. See the [paired changes](changes.csv) and [evaluation](evaluation.csv).
- **Recent rotations can be stale.** The original lineup projection reuses three prior rotations. It can still weight a player now reported out. Team-level injury inputs elsewhere do not directly change that projection. We tested two replacements below.

## Changes we tested

**Adjusted** compares each team's lineup-based two-way player ratings with its existing box-score impact estimates. It discounts the difference for low continuity, low recent overlap and expected minutes lost. A second input estimates the gap between bench and team strength scaled by minutes at risk. These weights are heuristics.

**Active** weights each five-player unit from the preceding 60 days by the product of its five pregame participation probabilities. The two features measure the retained share of historical possessions and the change in scoring rate, shrunk toward the unfiltered rate with 200 possessions of prior support. Missing projections give the unit zero weight. This approximation treats participation as independent and does not predict that five players will share the floor. The source is the [validated historical archive](../../Data/history/lineups.source.json). No same-day plays enter the features.

| Fixed comparison | 2023–24 | 2024–25 | 2025–26 | 2026–27 partial | Later bets | Later units | Later ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost raw | +14.48 | −1.01 | −13.90 | −1.00 | 28 | −14.90 | −53.21% |
| XGBoost adjusted | +1.48 | +1.27 | +20.50 | −1.00 | 29 | +19.50 | +67.24% |
| XGBoost active | +4.33 | −8.49 | +23.90 | −1.00 | 37 | +22.90 | +61.89% |
| Keras raw | −37.09 | +10.61 | −17.05 | No bets | 71 | −17.05 | −24.01% |
| Keras adjusted | −19.33 | +18.72 | +4.30 | No bets | 51 | +4.30 | +8.43% |
| Keras active | −36.18 | +18.85 | −10.25 | No bets | 59 | −10.25 | −17.37% |

The last three columns cover only the last two periods. The 95% ROI intervals for adjusted XGBoost and Keras were −33.79% to +186.95% and −49.35% to +78.17% respectively. Keras lost 3.80 units without its biggest winner. Two empty columns earned +23.70 units for XGBoost and −1.09 for Keras. Compared with that same-width control, adjusted XGBoost lost 4.20 units and adjusted Keras gained 5.39. We cannot attribute the apparent rebound to the new information alone.

## Hyperparameters and selection

The [reproducible grid](development.csv) includes 56 candidates per family plus empty-column diagnostics. Four [settings per family](selection.json) vary tree depth, learning rate, sampling and regularization or network width, dropout, learning rate and epochs. Each uses five fixed seeds. Seven feature sets test no lineup block, all raw ratings, offense and defense alone, the adjusted difference alone, both adjusted inputs, both active inputs and the five residuals from regressing lineup values on the existing inputs in the training fold. Each fit is evaluated with plain and damped probability corrections. Damping uses `expit(logit(fair) + 4 * (prediction - fair))` before chronological calibration to reduce the size of corrections at extreme prices.

We trained on earlier seasons only. The first training season was 2021–22. Each development season used its previous season for calibration. Model selection used 2023–24 and 2024–25, requiring at least 20 bets per season and log loss no more than 0.002 worse than the market in either season. We ranked by the weaker season's net units after a 1% haircut on winning profits and removal of the largest win, then lower mean log loss. Empty controls never compete. Later refits follow the [existing calibration protocol](../MARKET_STUDY.md) with the same 2% minimum estimated return.

Of 112 candidates, 26 XGBoost and five Keras variants earned positive units in both development periods. **Zero** remained positive in both after excluding prices over +400 and deducting 1% of winning profits. The development selections sharply reduced betting volume in the two later periods.

| Development selection | 2023–24 | 2024–25 | 2025–26 | 2026–27 partial | Later bets | Later units |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost depth 2, two-way, damped | +19.42 | +10.67 | −1.00 | −1.00 | 2 | −2.00 |
| Keras 24/8, six epochs, raw, damped | +13.13 | +12.56 | +1.40 | No bets | 4 | +1.40 |

The selected neural model had one winner. Removing it left −3.00 units. Both models changed profit sign when [leaving out individual seeds](stability.csv). We did not promote either. The alternative feature comparisons are diagnostics, not the winners of the earlier selection rule. These seasons have been reviewed repeatedly, and archived quote timestamps remain unverified. The intervals resample dates with fixed forecasts and omit the uncertainty of searching many configurations.

## Reproduce locally

With the full Python 3.11 dependencies, run from the repository root. The two bundled input snapshots support offline replay.

```bash
python -m src.forecast.lineup_study
python scripts/lineup_report.py --show
cat Data/Backtests/lineup-study/selection.json
cat Data/Backtests/lineup-study/changes.csv
```

The terminal shows later results for the selected models and diagnostics. The heatmap separates development years from the later total. Its interval describes net units across 5,000 resamples of the 186 later game dates. The ROI intervals in the evaluation file use active dates. The decisions file includes all passes and offered prices. To regenerate the [active-unit snapshot](../../Data/history/active-units.csv.gz) from local player and report history, run `python -m src.forecast.active_units` before the study.

The next useful test is prospective paper evaluation with a fixed model, timestamped offers and later closing benchmarks. Record the availability revision, projected starters and expected minutes at decision time. Compare the current features with a pregame starter-based projection, and report underdog price bands separately. Keep the same decisions even if a backtest subsequently makes a different setting look better.
