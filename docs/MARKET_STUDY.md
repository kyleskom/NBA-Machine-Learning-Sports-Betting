# NBA market comparison

The XGBoost and neural models that estimate errors in sportsbook probabilities both made a simulated profit on the most recent 1,149 games. **Neither showed consistent profitability across seasons.** We kept the live models and decision rule unchanged. These results are exploratory. We have examined these seasons repeatedly and cannot establish when the historical prices were available to a bettor.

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
| Independent XGBoost | 68.32% | 0.596329 | 942 | 279 | −103.61 | −11.00% |
| Independent neural network | 68.23% | 0.598410 | 949 | 278 | −109.30 | −11.52% |
| XGBoost combined | 69.36% | 0.569866 | 0 | 0 | 0 | — |
| Neural combined | 69.36% | 0.570040 | 0 | 0 | 0 | — |
| XGBoost market error | 69.45% | 0.569708 | 49 | 14 | +28.65 | +58.47% |
| Neural market error | 69.63% | 0.569964 | 42 | 8 | +1.95 | +4.64% |

The independent models learn a correction to a basketball simulation without odds inputs. The combined models learn a correction to the market log odds. The market-error models use squared error to learn the difference between a binary home win and the no-vig home probability, add that correction on the probability scale, bound it, then calibrate. No closing prices enter training.

### How stable was the market-error result?

| Season | Games | XGBoost bets | XGBoost units | Neural bets | Neural units |
|---|---:|---:|---:|---:|---:|
| 2023–24 development | 1,049 | 176 | −15.20 | 248 | −20.46 |
| 2024–25 development | 1,097 | 56 | −3.39 | 86 | +26.53 |
| 2025–26 | 1,078 | 48 | +29.65 | 40 | +3.95 |
| 2026–27 through December 25 | 71 | 1 | −1.00 | 2 | −2.00 |

The earlier rows use the same settings with rolling fits and the preceding season for calibration. Those seasons informed previous research and are sensitivity checks. The main comparison uses the last two rows only.

- The 95% ROI intervals from 5,000 resamples of active dates were −12.13% to +136.85% for XGBoost and −57.45% to +80.41% for Keras. Both include losses. These intervals treat forecasts as fixed and omit the effect of comparing multiple models.
- Removing the biggest win left +20.55 and −6.15 units respectively. Excluding prices over +400 and trimming winning profits by 1% left +15.61 on 15 bets and +0.42 on 16 bets. Omitting one ensemble member at a time yielded +20.80 to +31.65 for XGBoost and −9.50 to +13.40 for the neural network.
- XGBoost made 42 away picks and seven home picks. Its returns were negative in each active month from March 2026 onward. The apparent edge depends on a small number of high payouts. Both paired log-loss improvement intervals include zero.
- On totals the simulator returned +8.64 units on 41 paper bets, with 26 wins and a 95% ROI interval of −4.65% to +60.07%. Only 71 games had both payout prices, all in the partial season. Over all 1,149 non-push totals the simulation had worse log loss than 50/50. Neither combined ensemble found a qualifying totals bet.

## Data and feature coverage

1. **Markets.** The built-in replay calculates median fair probability, book count, range, dispersion, quote age, change per hour, volatility of successive changes and movement around a received injury revision. The separate closing-line value audit compares a recorded offer with a median of at least three later fresh books two minutes before tip. No eligible historical pairs existed at our decision times. Unsupported columns dropped out before training. Missing closing value remains unknown.
2. **Five-player units.** We matched NBA GameRotation intervals and play-by-play to prior verified games. We approximate possessions by successive attempts and turnovers until the offense or period changes. Dead-ball substitutions and technical free throws can affect attribution. Weekly regularized offense and defense estimates use up to two prior years. Depth, continuity and shrunk net performance use earlier rotations and lineup combinations. The study froze receipts on December 26, 2026 at 17:37:08 UTC. Of 241 downloaded pairs, three fell on the last game date and ten failed validation. The other 228 supplied 45,501 estimated possessions. Both teams had enough prior lineup evidence for 594 of 1,149 test games. Remaining games use neutral values and a coverage flag. The longer backfill changes future runs.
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

Lineup collection can take many hours. Run only one downloader per database. Repeating the command skips cached source pairs. Use `--limit 10` for a small initial run or `--audit` to inspect counts without network access. A partial import or audit rejection can return nonzero. Review the errors, since a cached pair can fail reconciliation. Raw payloads stay in the local player database. [Earlier injury reports](HISTORICAL_INJURIES.md) require a separate cutoff and stay out of the main study.

The full run writes to `Data/Backtests/market-study/`. The frozen replay writes to `Data/Backtests/market-replay/`. See `evaluation.csv` for season and pooled metrics, `predictions.csv` for every paper decision, `stability.csv` for seed checks, `earlier.csv` for development seasons and `market-heatmap.html` for the chart. The full run also exports `players.csv`, `minute-evaluation.csv`, `features.csv`, `simulation.csv`, `score-audit.csv` and the compressed snapshot. The frozen replay does not query later local closing prices.

### Separate consensus check

```bash
python -m src.markets.consensus
python scripts/consensus_audit.py
python -m src.markets intelligence --day 2026-12-25 --as-of 2026-12-25T16:45:00-05:00
python -m src.markets clv --day 2026-12-25
```

Checking the 98 dates with gaps in the historical payout archive returned no more sportsbook rows for 462 NBA finals. [Verified consensus records](../Data/history/consensus-2026.csv) are separate. See the [source metadata and transformations](../Data/history/consensus-2026.source.json). On a checkout with local NBA logs, use `python -m src.markets.consensus --csv Data/history/consensus-2026.csv` for the offline import.

The existing `2026/major` source is [minmaxxxer, NBA 2026–27 Odds and Results](https://huggingface.co/datasets/minmaxxxer/nba-odds-2026-27), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We matched 422 of 424 records to exact NBA scores, including 379 games without local payout pairs. Only 268 of those met the report and rotation requirements. The odds-blind simulator scored 0.64106 log loss versus 0.62258 at the open and 0.62112 at the close. The importer saves source attribution and a content hash locally. These price summaries lack quote timestamps. They offer no execution or closing-line evidence and do not enter profit calculations.
