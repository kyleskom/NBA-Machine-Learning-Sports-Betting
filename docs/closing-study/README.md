# Late injury news, underdog calibration and forward testing

**Neither model showed consistent profitability.** The previous adjusted lineup models remain the controls. The experiments leave the standard forecasts unchanged. The prospective trial records simulated decisions only.

## What changed in the backtest

We reran five-seed XGBoost and Keras ensembles against the same archived moneylines. Each refit uses seasons strictly before the forecast season. Calibration uses prior out-of-fold forecasts. One simulated unit is at risk per pick above or at the 2% estimated return threshold. A win earns the posted net payout. The prices have no verified quote clock, so a pick does not establish that its price was available after the news.

**Calibration.** We compared [18 settings](calibration.csv) on the 2023–24 and 2024–25 development seasons, averaging log loss equally over seasons, both families and three lineup inputs. The selected formula adds a favorite tilt and a weighted model correction to the market log odds. Both change sign when teams swap. The weight stays between zero and one. This limits changes in the implied probability of longshots. The tilt and weight penalties are 500 and 20, centered on zero and one. Development log loss improved against Platt calibration in all 12 comparisons, but performance deteriorated slightly in the later seasons.

| Adjusted lineup model | Calibration | Later picks | Wins | Net units | Log loss |
|---|---|---:|---:|---:|---:|
| XGBoost | Platt | 29 | 8 | +19.50 | 0.56983 |
| XGBoost | Market anchored | 0 | 0 | 0.00 | 0.57004 |
| Keras | Platt | 51 | 11 | +4.30 | 0.57006 |
| Keras | Market anchored | 8 | 4 | +9.65 | 0.57027 |

The full comparison uses 1,149 games from 2025–26 and the first 71 covered games of 2026–27 through December 25. We have reviewed these seasons before. Four even-priced games have no underdog and are omitted from the [probability bands](underdogs.csv). The new XGBoost calibration never cleared the threshold. The neural result comes from just eight picks and the price-capped stress test fell from +7.69 to +5.16 units.

**Late reports.** The built-in NBA collector recovered 1,093 of 1,094 evening PDFs on dates with afternoon coverage, including 70,129 player status records. Both NBA filename formats failed for November 13, 2024. We accepted the 6:30 pm Eastern report only with publication by 6:45 pm and at least 15 minutes before tip. Of 5,518 games, 275 tipped too early and 11 lacked the report. The [paired snapshot](../../Data/history/late-lineups.csv.gz) preserves the exclusions, report digest, published time, actual later receipt and six home-minus-away changes plus sums. A recovered report supports a historical simulation only.

We retrained on the 5,232 covered games in expanding folds. The later comparison below uses **1,086 identical games** with Platt calibration. It has its own training sample, so compare within this table. The refresh replaces the six report features only, keeping earlier simulation and rotation estimates fixed. The changes variant adds lost minutes from absences and uncertain players, largest loss, creation, depth and perimeter shifts to the early inputs. The zero control adds six empty columns because width affects tree sampling and neural initialization.

| Input | XGBoost picks | XGBoost units | Keras picks | Keras units |
|---|---:|---:|---:|---:|
| Afternoon | 34 | +17.30 | 51 | +10.30 |
| Refresh | 23 | +16.60 | 52 | −11.55 |
| Six zeros | 39 | +30.60 | 49 | +12.30 |
| Six changes | 38 | +23.20 | 78 | −5.61 |

In [456 games with changed projections](changes.csv), XGBoost earned +7.20 with changes versus +6.10 with zeros. The other 630 games lost 8.50 units relative to zeros after refitting. Keras lost ground in both groups. XGBoost with changes lost 6.09 and 16.55 units in the two development seasons, earned 24.20 in 2025–26 and lost its one current-season pick. Its later 95% day-bootstrap ROI interval spans −21% to +150%. See [all refits, intervals and price stress tests](evaluation.csv). The cap excludes prices above +400 and the stress test deducts 1% of winning profits. Blank intervals indicate fewer than ten active dates.

## Reproduce offline

From the repository root with Python 3.11 and the full requirements installed, run the following. The first two commands train from bundled snapshots. They leave the live ledger untouched.

```bash
env/bin/python -m src.forecast.underdogs
env/bin/python -m src.forecast.closing_study
env/bin/python -m unittest Tests.test_prospective Tests.test_late_lineups Tests.test_price_history Tests.test_underdogs -v
```

The commands print comparison tables. Full development rows are in `Data/Backtests/underdogs/`. The second command writes the seasonal evaluation, probability bands, changes and per-game decisions under `Data/Backtests/closing-study/`.

The optional repository-wide stored-data gate still flags legacy datasets and raw historical sources. The audit found no issue in the derived `dataset_pregame` table. None of the flagged raw game keys matched a backtest game. All 5,518 paired moneylines and winners matched the pregame join. The existing NBA reconciliation explains five total-score differences. No legacy rows were rewritten.

## Price and lineup evidence

The [archive inventory](../../Data/history/prices-untimed.source.json) covers the December 11–26, 2026 requests. We matched 79 NBA finals to 632 [game and book records](../../Data/history/prices-untimed.csv.gz) across eight books. The archived opening and latest pairs have no publication times. The available live receipts had zero eligible pregame and two-minute closing pairs. The archive is kept out of forecasts, fills and closing-line value (CLV). Historical daily lineup feeds can be rewritten after games. We only score five confirmed starters per team from a receipt before tip. A pregame check on December 26 matched 18 of 20 confirmed players to the five highest projected minutes on each of four teams. Projected lineups remain ungraded. This small sample does not support training a starter effect.

With the [historical player setup](../MARKET_STUDY.md) and local databases, refresh or audit sources as needed. The late-report fetch is resumable and returns nonzero on incomplete coverage. Export separately after reviewing missing dates. The price archive reads local cached snapshots if you omit `--fetch`.

```bash
env/bin/python scripts/late_lineups.py --fetch
env/bin/python scripts/late_lineups.py --export Data/Backtests/late/rebuilt.csv.gz
env/bin/python -m src.markets.price_archive --from-day 2026-12-11 --through 2026-12-26 --fetch
env/bin/python -m src.markets.history
```

## Forward test

The [local registration](registration.json) froze two five-member ensembles on data through December 25, 2026 and both calibration methods. The next 14 full slates comprise 110 games from December 27 through January 9. The registration has zero decisions at inception. A fresh database registers its own next 14 slates. Rerunning freeze on the same database verifies the fitted files and keeps the original schedule.

```bash
env/bin/python -m src.forecast.prospective freeze
env/bin/python -m src.forecast.prospective status
# Optional, in the foreground only. Stop with Ctrl-C.
env/bin/python -m src.forecast.prospective run
```

Training and status work offline. Collection requires the existing local NBA player logs, report history, recent rotations, team snapshots and network access. The foreground worker uses the existing scheduler, refreshes regular-season logs and recent rotations before the slate, and checks prices, reports and finals. It exits after the last finals window. It does not install or enable a background service. Keep the machine awake while collecting. As an alternative to the worker, use `env/bin/python -m src.forecast.prospective observe` for a single enrolled slate today. Repeat before the closing benchmark and after final scores, adding `--day YYYY-MM-DD` for a past slate. An elapsed window cannot be recovered.

- The first eligible forecast including a pass is fixed per game and model. A game needs its registered tip, 30–90 minutes of lead, covered player inputs and three fresh two-sided moneylines. The market input is the median no-vig home probability. This differs from the single archived pair used in training. The latest received injury report drives the player projection. Starter overlap and status changes are separate diagnostics.
- Each model checks the best available side and book at the 2% threshold. A second request after 35 seconds must confirm the same or better price at that book within 120 seconds. Only confirmed paper fills can earn units. A later three-book median at two minutes before tip estimates closing value. Missing benchmarks remain ungraded.
- Status reports elapsed fixtures, forecast counts, model and market log loss, fills, settled units, ROI and mean CLV. The comparison includes all graded forecasts, even passes. Missed games stay in the cohort. Review coverage before interpreting results. Keep `Data/market_observations.sqlite`, `Data/player_observations.sqlite` and `Models/candidates/forward/` together locally.
