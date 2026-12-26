# NBA market comparison

The [follow-up study](lineup-study/README.md) separates changes in model input width from the effect of the lineup values. It also tests adjusted injury and rotation features and reports the full development search.

**More lineup history reduced simulated moneyline profit for both models.** On the same 1,149 games the XGBoost market-error model went from +28.65 to −14.90 units and the neural network from +1.95 to −17.05. No live models, stakes or selection rules changed. These are exploratory results on seasons examined repeatedly. The historical prices lack verified quote times.

## Reproduce the study offline

Use Python 3.11 from the repository root. The [frozen research archive](../Data/market-study.csv.gz) contains 5,518 games, team-level pregame features, archived prices and separately identified outcomes. No player database, network access or live collector is needed for this replay.

```bash
python -m pip install -r requirements.txt
python -m src.forecast.research --frozen
python scripts/market_heatmap.py --out Data/Backtests/market-replay --show
cat Data/Backtests/market-replay/earlier.csv
cat Data/Backtests/market-replay/stability.csv
```

The terminal shows a row per model and feature set. The heatmap compares each variant with the market or a 50% totals baseline, then with the previous player ensemble. Green indicates lower log loss. Estimates use matching games and 3,000 paired resamples of dates. A blank group means that no prior fold supported the feature. These comparisons measure the effect of refitting, including any change in model initialization due to input size.

## Moneyline paper results

Each forecast uses earlier seasons. We average five fixed seeds of each family, using the prior study's XGBoost depth-two configuration and Keras 24/8 architecture. We calibrate on predictions made before the test block, starting in 2024–25. The first test used 4,369 earlier games, including the calibration season. We refit for the 71 games in the partial 2026–27 sample. The minimum estimated return remained 2%, risking one unit per qualifying bet. No price cap applies unless specified.

| Model on 1,149 games | Accuracy | Log loss ↓ | Bets | Wins | Net units | ROI |
|---|---:|---:|---:|---:|---:|---:|
| Market without margin | 69.45% | 0.570127 | 0 | 0 | 0 | — |
| Independent XGBoost | 68.76% | 0.596105 | 942 | 278 | −105.59 | −11.21% |
| Independent neural network | 68.06% | 0.598130 | 946 | 277 | −107.42 | −11.36% |
| XGBoost combined | 69.36% | 0.569962 | 0 | 0 | 0 | — |
| Neural combined | 69.45% | 0.570011 | 1 | 0 | −1.00 | −100.00% |
| XGBoost market error | 69.54% | 0.569946 | 28 | 2 | −14.90 | −53.21% |
| Neural market error | 69.45% | 0.570266 | 71 | 10 | −17.05 | −24.01% |
| XGBoost market error without lineups | 69.54% | 0.569693 | 49 | 15 | +36.80 | +75.10% |
| Neural market error without lineups | 69.45% | 0.569913 | 68 | 14 | −1.09 | −1.60% |

The independent models learn a correction to a basketball simulation without odds inputs. The combined models learn a correction to the market log odds. The market-error models use squared error to learn the difference between a binary home win and the no-vig home probability, add that correction on the probability scale, bound it, then calibrate. No closing prices enter training.

### What changed when we added the history?

The [prior snapshot](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/blob/fda0348a3ca242efe3c09d7d5f69aad0e41700cb/Data/market-study.csv.gz) had prior lineup coverage for 594 test games. The new snapshot covers all 1,149. Only the lineup columns differ across all 5,518 rows. Game keys, score labels, prices, other features, seeds, calibration windows and the 2% cutoff stayed fixed.

| Market-error model | Old bets | New bets | Shared bets | Profit on dropped bets | Profit on added bets | Change in units |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 49 | 28 | 20 | +35.55 | −8.00 | −43.55 |
| Neural network | 42 | 71 | 38 | −4.00 | −23.00 | −19.00 |

XGBoost dropped 12 winners and added eight losses. The neural network added 33 bets with two winners. The 95% intervals for the change in net units were −77.60 to −14.40 and −33.90 to −2.30 respectively, using 5,000 paired resamples of the same 186 game dates with forecasts fixed. This comparison measures the effect of refitting on this sample. It cannot establish how the models will perform next season.

After seeing these losses, we ran a diagnostic that removed all lineup inputs while retaining the other player, injury and simulation features. XGBoost returned +36.80 units, all from 2025–26 (+38.80), followed by two losses in 2026–27. Its 95% ROI interval was −4.31% to +166.59%. With prices capped at +400 and 1% deducted from winning profits it returned +9.93 units on just 12 bets. The neural network lost 1.09 units across 68 bets. Both models had the same winner accuracy with and without lineups. The changes in probability affected which prices cleared the betting threshold. The comparison was added after reviewing the results and needs prospective testing.

The XGBoost result without lineups was positive when omitting any one of the five seeds (+31.80 to +39.80 units). It lost 15.20 units in 2023–24 and 2.97 in 2024–25. The equivalent neural model lost 20.46 and gained 18.49 respectively. Only one of the four XGBoost periods was profitable. We would evaluate this configuration on new games with timestamped, executable prices before considering any change to the default forecast.

### How stable was the market-error result?

| Season | Games | XGBoost bets | XGBoost units | Neural bets | Neural units |
|---|---:|---:|---:|---:|---:|
| 2023–24 development | 1,049 | 144 | +14.48 | 319 | −37.09 |
| 2024–25 development | 1,097 | 60 | −1.01 | 94 | +10.61 |
| 2025–26 | 1,078 | 27 | −13.90 | 71 | −17.05 |
| 2026–27 through December 25 | 71 | 1 | −1.00 | 0 | 0.00 |

The earlier rows use the same settings with rolling fits and the preceding season for calibration. Those seasons informed previous research and are sensitivity checks. The main comparison uses the last two rows only. Across all four blocks, XGBoost lost 1.43 units on 232 bets and the neural model lost 43.53 units on 484 bets.

- The 95% ROI intervals from 5,000 resamples of active dates were −100% to +20.38% for XGBoost and −66.27% to +24.86% for Keras. Both paired log-loss improvement intervals include zero. These intervals treat forecasts as fixed and omit the effect of comparing multiple models.
- Excluding prices over +400 and trimming winning profits by 1% left −7.00 units on seven bets and −3.50 on 23 bets respectively. Omitting one ensemble member at a time yielded −12.60 to −2.40 units for XGBoost and −20.55 to −11.06 for the neural network.
- On totals the simulator returned +8.64 units on 41 paper bets, with 26 wins and a 95% ROI interval of −4.65% to +60.07%. Only 71 games had both payout prices, all in the partial season. Over all 1,149 non-push totals the simulation had worse log loss than 50/50. Neither combined ensemble found a qualifying totals bet.

## Data and feature coverage

1. **Markets.** The built-in replay calculates median fair probability, book count, range, dispersion, quote age, change per hour, volatility of successive changes and movement around a received injury revision. The separate closing-line value audit compares a recorded offer with a median of at least three later fresh books two minutes before tip. No eligible historical pairs existed at our decision times. Unsupported columns dropped out before training. Missing closing value remains unknown.
2. **Five-player units.** We matched NBA GameRotation intervals and play-by-play to prior verified games. We approximate possessions by successive attempts and turnovers until the offense or period changes. Dead-ball substitutions and technical free throws can affect attribution. Weekly regularized offense and defense estimates use up to two prior years. Depth, continuity and shrunk net performance use earlier rotations and lineup combinations. The study froze receipts on December 26, 2026 at 19:06:04 UTC. The two-year lookback and weekly cutoffs brought 9,250 verified games into the lineup input window. Only games from earlier dates contribute. All 5,518 research rows now have coverage for both teams.
3. **Availability.** We used 1,094 of 1,102 afternoon report dates and 69,527 entries. The 4:45 pm Eastern cutoff requires publication by the decision and at least 30 minutes to tip. Each quarterly XGBoost fit uses earlier quarters to learn probability of minutes and conditional playing time. Predictors include earlier participation by status, recent workload, reason groups, time to tip, previous designation and team reporting frequency. The model conserves 240 regulation minutes, honors confirmed absences and caps, and estimates uncertainty by role. Mean absolute error across 35,418 player-games fell from 6.47 minutes for recent rotations to 5.44 with fixed status weights and 4.77 with learned projections. Brier score for 2,466 uncertain statuses improved from 0.18160 to 0.16598. Doubtful players still played less often than forecast (0.63% observed versus 2.35% predicted). A missing designation does not confirm health.
4. **Simulation.** We ran 2,048 seeded draws per game. Each samples player participation and workloads, redistributes team minutes, varies shared pace and simulates possession scoring and overtime. The scoring distribution uses the existing opponent-adjusted ratings. Replacement creation credit, three-point conversion, one-point frequency and pace variability are modeling assumptions. The score draws ignore sportsbook prices. Only the totals comparison uses the posted line to classify draws.
5. **Model comparison.** Single-group refits add one family of inputs to the previous calibrated ensemble. The combined fit includes all supported groups. We matched five conflicting archived scores to verified NBA finals in memory. Features, labels, selections, model stability and scores are separate outputs. Research fits are temporary and never place wagers.

## Refresh history and rerun

Use the [normal team and odds refresh](../README.md#refresh-and-reproduce) first. The NBA player archive contains 522,156 observations from 24,845 verified regular-season and playoff finals from 2007–08 through December 25, 2026. Unreconciled games and conflicting revisions remain quarantined. The supplementary CSV adds 20,859 official schedule rows and supersedes conflicting postponed fixtures. All verified game keys have a tip time. Historical times may have been revised after a game.

```bash
python scripts/backfill_player_logs.py --first-year 2007 --last-year 2025
python -m src.Players.ingest --season 2026-27
python scripts/backfill_schedule.py
python -m src.Process-Data.Get_Injury_Data --backfill
python -m src.Process-Data.Create_Games --injuries
python scripts/backfill_lineups.py --start 2007-10-01 --end 2026-12-25 --newest-first
python scripts/backfill_lineups.py --start 2007-10-01 --end 2026-12-25 --audit
python -m src.forecast.research
python scripts/market_heatmap.py --show
```

Lineup collection can take many hours. Run only one downloader per database. Repeating the command skips cached source pairs. Use `--limit 10` for a small initial run or `--audit` to inspect counts without network access. The audit exits nonzero if any game is missing or rejected. Raw pairs stay in the local player database. [Earlier injury reports](HISTORICAL_INJURIES.md) require a separate cutoff and stay out of the main study.

The full run writes to `Data/Backtests/market-study/`. The frozen replay writes to `Data/Backtests/market-replay/`. See `evaluation.csv` for season and pooled metrics, `predictions.csv` for every paper decision, `stability.csv` for seed checks, `earlier.csv` for development seasons and `market-heatmap.html` for the chart. The full run also exports `players.csv`, `minute-evaluation.csv`, `features.csv`, `simulation.csv`, `score-audit.csv` and the compressed snapshot. The frozen replay does not query later local closing prices.

### Historical lineup archive

The [lineup file](../Data/history/lineups.csv.gz) contains 1,236,617 rows from 24,643 games, covering 4,740,057 estimated possessions from 2007–08 through December 25, 2026. Each row combines a game's possessions for one offense and one pair of five-player units. Team IDs are numeric and the space-separated player IDs use the same `nba:` prefix as the player logs. Points and possessions describe **completed games**. Use them only for later dates.

We matched all 24,845 verified finals to play-by-play and obtained 24,841 rotation pairs. Four rotation responses were empty for one or both teams after a second check. We excluded another 198 pairs for conflicting minutes (109), invalid rotations (65), incomplete or inconsistent play-by-play (16), unknown teams (7) or a player scoring mismatch (1). The [source manifest](../Data/history/lineups.source.json) lists every gap, season counts and the file digest.

We used the existing NBA Stats collector and [SportsDataverse's raw NBA Stats archive](https://github.com/sportsdataverse/hoopR-nba-stats-raw/tree/c9542ad1746ab120f5dee55bb8fe99d6a31ea606), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The importer checks game identity before caching either response. The audit checks five players per team, minutes, clocks and final scores. Older feeds encode many non-scoring events as 0–0. When replay notices or out-of-order scores conflict, the parser accepts reconstructed scoring only if individual field goals and free throws add up to every player's verified points and the final score.

To use a local mirror, point `--archive` at the directory containing `gamerotation/YYYY/GAME_ID.json` and `playbyplayv3/YYYY/GAME_ID.json`. The year is the season's ending year. Add `--offline` to disallow network requests. Otherwise the collector requests missing files from NBA Stats.

```bash
python scripts/backfill_lineups.py --start 2007-10-01 --end 2026-12-25 \
  --archive Data/Backtests/nba-raw/mirror/nba_stats/json --newest-first
python scripts/backfill_lineups.py --start 2007-10-01 --end 2026-12-25 \
  --audit --export Data/Backtests/lineups.csv.gz > Data/Backtests/lineup-audit.json
```

### Separate consensus check

```bash
python -m src.markets.consensus
python scripts/consensus_audit.py
python -m src.markets intelligence --day 2026-12-25 --as-of 2026-12-25T16:45:00-05:00
python -m src.markets clv --day 2026-12-25
```

Checking the 98 dates with gaps in the historical payout archive returned no more sportsbook rows for 462 NBA finals. [Verified consensus records](../Data/history/consensus-2026.csv) are separate. See the [source metadata and transformations](../Data/history/consensus-2026.source.json). On a checkout with local NBA logs, use `python -m src.markets.consensus --csv Data/history/consensus-2026.csv` for the offline import.

The existing `2026/major` source is [minmaxxxer, NBA 2026–27 Odds and Results](https://huggingface.co/datasets/minmaxxxer/nba-odds-2026-27), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We matched 422 of 424 records to exact NBA scores, including 379 games without local payout pairs. Only 268 of those met the report and rotation requirements. The odds-blind simulator scored 0.64106 log loss versus 0.62258 at the open and 0.62112 at the close. The importer saves source attribution and a content hash locally. These price summaries lack quote timestamps. They offer no execution or closing-line evidence and do not enter profit calculations.
