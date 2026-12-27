# Phase 2 · Verified game data and matched evaluation

**Keep the v1 control and real-money PASS.** The corrected candidate improves totals prediction on the matched sample. Its moneyline probabilities still have higher log loss than the no-vig market. The repaired data is useful for later research. The results do not justify promoting a model or placing a wager.

## Run the offline repair

Use the same Python 3.11 forecast environment as [Phase 1](BASELINE.md). Close writers first. The full run requires the existing private `Data/player_observations.sqlite` containing verified finals. A public checkout can run the fixture tests and reproduce the frozen source audit. If the observations database is absent, the full command stops without creating a database, fetching a feed or substituting scheduled games.

```bash
python -m src.forecast.baseline check
python -m unittest Tests.test_calendar_v2 Tests.test_snapshots_v2 Tests.test_pregame_v2 Tests.test_quality_v2 -v
python -m src.forecast.repair my-first-v2-run
```

The repair requires a new run name. The ignored directory `Data/Backtests/phase-2/my-first-v2-run/` contains five files. Keep them private.

| File | How to use it |
|---|---|
| `report.json` | Check the code revision, source and model hashes, quality gate, parity dates and matched evaluation. Written last after validation. |
| `findings.json` | Trace each of the 599 original flags to its evidence and disposition. |
| `audit.csv` | Inspect eligibility for every priced game, the prior appearances, observed and expected games played, last game included in each aggregate, and label changes. |
| `pregame-v2.csv.gz` | Inspect the accepted games. Read with pandas `float_precision="round_trip"`. Use the explicit feature schema in the report. The file includes outcome labels and audit metadata which are never model inputs. |
| `matched.csv` | Recheck each walk-forward forecast, posted prices, verified outcome, paper pick and gross units on the common sample. |

The run uses the [locked inputs](baselines/phase-1.json), local verified player logs and existing schedules. It never requests paid or live data. All three fits run in memory. No new weights, alerts or changes to the [registered trial](closing-study/registration.json) are deployed. The [source register](data-sources.json) still flags unverified rights for the underlying data and derived bundles. Free access alone does not authorize new collection, publication or wagering use.

## What changed

The [appearance calendar](../src/forecast/calendar_v2.py) contains 24,847 verified finals across regular seasons and playoffs. It checks team IDs and opponents, points, minutes including overtime, dates and home/away assignments. It also recomputes each game's player-record fingerprint and compares it with the one saved at ingestion. Eleven additional neutral-site games have independently consistent team and player records but ambiguous home assignments. They contribute to appearance history only. Their home/away labels stay quarantined.

Rest counts Eastern calendar days since either team's previous verified game, regardless of venue or price availability. A back-to-back counts as one. The stored interval caps at seven and the existing model clips it at four. A scheduled or quoted game without a matching appearance can make the subsequent interval uncertain. The [builder](../src/forecast/pregame_v2.py) excludes the affected row until a verified appearance supersedes that gap. This covers missing Play-In and Cup records, as well as conflicting dates around postponements. Changing cities or team names does not reset history.

The [snapshot audit](../src/forecast/snapshots_v2.py) verifies each team's identity, feature values, regular-season games played, wins, losses, points and margin against the appropriate prefix of the calendar. It found **5,535 team records across 4,742 priced games** where the named snapshot omitted the game on its own date. The old aggregate remains usable only when its earlier contents reconcile. Each row records its last included game separately from the last appearance used for rest. Playoff appearances change rest while regular-season aggregates remain frozen. No snapshot is moved forward a day.

Of 17,866 pregame rows, the original price filter already removed nine unusable quotes. Of the remaining 17,857, v2 retains **17,732 games** including 1,090 playoff games. It excludes 58 without a verified oriented final, 66 with unresolved prior appearances, and one Minnesota snapshot on December 25, 2026 with reported points per game of 115.2 versus 115.548 reconstructed. These exclusions can affect selection bias. Keep reporting them in subsequent experiments.

Rest changed on 13,317 retained games across 22,689 team records. The Lakers and Suns on October 26, 2023 each last played October 24, so both intervals change from one to two. Ten scores and margins changed. No winner changed. Three totals grades flipped, including the Thunder beating the Clippers 116–98 on January 2, 2025. The verified 214 points settle under 215. Two June 2022 moneyline strings with trailing nonbreaking spaces keep the same numeric prices. The export is reloaded and its training fingerprint checked.

## Disposition of Phase 1 findings

The [candidate gate](../src/forecast/quality_v2.py) runs the original validators against the accepted data and cross-checks prices, score arithmetic, unique slates, final identities, prior dates and team inputs. It fails on changes to the reviewed issue inventory, even if the total count is unchanged. The v1 database audit still fails on the original evidence by design.

| Status | Flags | Action |
|---|---:|---|
| Resolved in v2 | 497 | Rechecked 484 postgame feature flags against prior snapshots, used verified finals for 8 suspect scores and 2 source mismatches, and verified both participating teams on 3 partial snapshots. |
| Quarantined | 82 | Kept out 68 suspect total lines, 7 invalid margins and 7 questionable raw odds scores. No guessed prices or results. |
| Excluded | 20 | No retained candidate depended on the remaining 13 suspect scores, 6 postgame flags or 1 partial snapshot. |

These are source flags across overlapping tables. One game can have multiple flags. The 125 excluded priced games are a separate count.

## What the repairs changed in the backtest

The walk-forward comparison uses 1,355 of the original 1,383 test games. It holds prices, evaluation dates, verified outcomes and the 2% expected-return policy fixed. The first model uses the original training set. The second uses only the retained training keys with original inputs and labels. The third uses the same retained training keys with v2 inputs and labels. Each uses the same validation procedure. The selected moneyline penalty changed from 5,000 to 500 when the training sample narrowed and stayed at 500 after the repairs.

| Model | Moneyline accuracy | Moneyline log loss ↓ | Totals accuracy | Totals log loss ↓ | Paper bets | Gross units |
|---|---:|---:|---:|---:|---:|---:|
| No-vig market | 68.49% | 0.577948 | — | — | — | — |
| Original v1 | 68.71% | 0.578254 | 49.89% | 0.693036 | 1 | −1.00 |
| Original inputs on retained keys | 68.78% | 0.578653 | 50.11% | 0.693098 | 57 | +1.27 |
| Corrected v2 | 69.00% | 0.578461 | 51.51% | 0.692673 | 44 | +0.24 |

The change in training coverage explains much of the increase in bets. Against the matched control, the repairs lowered log loss slightly and reduced gross returns. The corrected model had a 14-unit maximum drawdown. Its day-bootstrap 95% ROI interval runs from roughly −54% to +69%. All 44 paper bets came from the earlier 1,279-game test period. There were none in the final 76 games. The retrospective sample lacks verified DraftKings NY receipt times and fills. No totals returns are estimated.

## Boundaries for future work

- Historical and live-style builders select the latest earlier snapshot in the same season, up to seven days old, and apply the same reconciliation checks. They produced identical feature vectors on 12 games across four dates, including a playoff slate. Tests also change later scores, lineup confirmations and injury receipts around the decision cutoff. The v2 forecast requires an aware receipt time matching its calendar and preceding tip. Historical team tables do not establish exact receipt times.
- The v2 research and forward paths are opt-in. A disagreement with the prior player-game date blocks the forward feature row. Version checks keep v2 features separate from frozen v1 weights. The default CLI, Flask board and registered trial continue to use v1.
- Phase 3 should measure free, time-stamped price coverage and compare contemporaneous offers before any claim about attainable returns. Reconcile the 125 dropped fixtures only with independent evidence. Preserve the original prices, excluded keys and this run for comparison.
