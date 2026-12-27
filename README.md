# NBA pregame forecasts and paper betting

Estimate moneyline probabilities and the probability of going over a posted total. The CLI and Flask board share the same models, prices and team statistics. **Real-money decisions stay at PASS.** The optional paper ledger simulates fixed stakes locally. There is no bet placement.

Read the [comparison with master](docs/INTEGRATION_REVIEW.md) for changes to the data, how the three-book forecast works and the results of the verified model search.

For offline research, start with the [Phase 1 baseline and free data checks](docs/BASELINE.md). Run `python -m src.forecast.baseline check` before refreshing data or training. The audit needs no account, API key or live quotes. It reports existing data defects separately from reproducibility.

The [Phase 2 report and repair guide](docs/PHASE_2.md) covers the 599 historical flags, corrected scores and rest, and matched walk-forward results. With the private verified finals archive available, run `python -m src.forecast.repair my-first-v2-run` to build a separate offline candidate. The standard forecasts and trial remain on v1.

The [Phase 3 New York price capture guide](docs/PHASE_3.md) covers DraftKings and seven comparison books. Open [the private board](http://127.0.0.1:5000/ny) after starting Flask, or run `python -m src.markets.ny_worker board`. Both read local observations only. The separate collector requires an explicit free-tier opt-in. US reference prices cannot establish that an offer is available in New York.

## Quick start

Run from the repository root using Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-forecast.txt
python main.py -odds=draftkings
python main.py -odds=all             # compare DraftKings, FanDuel and BetMGM
python main.py -odds=all --json
python main.py                       # manually enter prices for upcoming games
python -m flask --app Flask.app run
```

The local Flask server is for development. Deploy `Flask.app:app` with a production WSGI server behind an authenticated, rate-limited proxy. Optional player details use a server-side `RAPIDAPI_KEY`. Rotate the previously committed key before enabling that service. The default models use team and market inputs. The [optional injury forecast](#optional-injury-forecast) also uses official NBA reports.

Choose `-odds=draftkings`, `-odds=fanduel`, `-odds=betmgm` or `-odds=all`. The CLI and Flask board read DraftKings from the [ESPN NBA scoreboard](https://www.espn.com/nba/scoreboard) and FanDuel and BetMGM from one [Covers NBA board](https://www.covers.com/sport/basketball/nba/odds) per refresh. No key is required. Each forecast uses one book's two current moneylines and its own optional total and spread. The model starts from that book's implied probabilities, so estimates can differ for the same game. JSON returns a flat list with book, source, source-specific event ID and receipt time. Match across sources by teams and tipoff.

Both displays can lag. Covers supplies the board's update minute as `provider_time`. ESPN supplies no comparable timestamp. Neither verifies a sportsbook's last price change or availability in New York. The game day uses Eastern time. Each automatic quote must precede tipoff and match the teams and start time in the available schedule. Opening prices never fill a missing side. If an entire request fails, the program can try SBR for the same book. An unavailable or suspended line on a retrieved board stays unavailable. Other books still use SBR. Manual entry uses the UTC schedule CSV. Check for postponements and changed start times first.

The default forecast checks price freshness again after inference. A provider timestamp must be no later than receipt and at most five minutes old. Without that timestamp the upstream age is unknown. A local observation expires after two minutes. For manual entry, that clock starts separately for each game when you enter its first moneyline. Prompts and retry messages go to stderr so `python main.py --json | python -m json.tool` works in a terminal.

The board skips suspended moneylines and games whose home and away teams are reversed from the schedule. A suspended total leaves the moneyline forecast available. If the automatic feed returns no usable prices for a scheduled slate, use manual entry with independently checked prices.

## Evaluation

[Full report](Models/evaluation.json) · [Forecast coefficients and input fingerprint](Models/forecast.json)

| Evaluation period | Games | Team-only accuracy | Favorite accuracy | Forecast accuracy | Forecast / market log loss | Paper bets | Net units |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oct 24, 2025 – Jun 13, 2026 | 1,306 | 68.99% | 68.45% | 68.68% | 0.57665 / 0.57626 | 1 | −1 |
| Dec 15–25, 2026, partial | 77 | 61.04% | 67.53% | 67.53% | 0.61834 / 0.61873 | 0 | 0 |

The market benchmark removes the book margin by normalizing both implied probabilities. Lower log loss is better. On 2025–26 the team-only logistic model got the most winners right but lost 106.06 units on 1,001 simulated bets. The default model gave probabilities much closer to the market. One qualifying bet cannot establish a profitable edge. The totals model got 49.54% right in 2025–26 and 55.84% in the small current sample, excluding pushes. No totals returns are claimed.

The moneyline model uses regularized logistic regression with market log odds as a starting point. It adjusts for favorite strength, early-season uncertainty in net rating and win rate, effective shooting, turnovers, offensive rebounding, free throws, rest and back-to-backs. Totals use the offered line, scoring relative to the line, estimated pace, three-point attempt share, fatigue and matchup imbalance. Pushes are excluded only from fitting and evaluating the binary totals outcome.

We choose the model and penalty using pooled log loss on expanding validation seasons starting in 2022, 2023 and 2024. Each following October starts a new evaluation block fitted on earlier dates only. Historical lines lack verified quote times. These are retrospective comparisons on development data, including a previously reviewed 2025–26 season. Actual execution, slippage, lineup availability and attainable returns remain unverified.

## Capture and settle paper observations

Automatic `--record` still uses SBR and requires a single book. The on-demand ESPN and Covers displays are separate from the paper ledger, historical collection, training and the private NY board.

```bash
python main.py -odds=fanduel --record
python -m src.Process-Data.Get_Odds_Data --sportsbook fanduel
python main.py --settle
```

Each book, matchup, day and model keeps its first observation, including passes. Timestamps record local retrieval. The paper rule risks one unit on the higher estimated moneyline return when it reaches 2% per unit. Settlement requires the recorded tip time to have passed and a matching local final with a valid score and margin. Games missing a valid final or rescheduled to another date remain open. Results across books may overlap. The ignored `Data/paper.sqlite` file stays local.

## Multi-book prices, player reports and feature importance

```bash
python -m src.forecast.capture
python -m src.markets coverage --day 2026-12-25
python -m src.Players.ingest --season 2026-27
python scripts/feature_heatmap.py
```

The opt-in capture command records one Eastern slate across available books and joins official NBA injury and lineup reports. It keeps a separate paper control with delayed price checks. Partial coverage returns a nonzero exit code and preserves successful observations. See the [collection and replay guide](docs/CAPTURE.md) for scheduling, diagnostics and historical cutoffs.

Open `Data/Backtests/feature-importance/heatmap.html` after running the last command. It compares current inputs and candidate groups across four chronological seasons, with CSVs for further analysis. Use `--years 2024 2025` to select season start years or `--out PATH` to choose a directory. The [research plan](docs/BETTING_RESEARCH_PLAN.md) explains the single qualifying bet, feature tests and open experiments. New observations stay local and do not affect the deployed model.

## Refresh and reproduce

```bash
# Collect prior-day NBA stats and recent complete sportsbook results
python -m src.Process-Data.Get_Data
python -m src.Process-Data.Get_Odds_Data --sportsbook fanduel
# Revisit a configured season when needed
python -m src.Process-Data.Get_Data --backfill --season 2026-27
python -m src.Process-Data.Get_Odds_Data --backfill --season 2026-27 --sportsbook fanduel
# Rebuild the separate pregame table and run the experiment
python -m src.Process-Data.Create_Games
python -m src.forecast.train --through 2026-12-24
```

The last command writes candidate coefficients, evaluation JSON and game-by-game predictions to `Data/Backtests/forecast/`. Omit `--through` to fit through yesterday Eastern. This cutoff applies to the deployable fit. Evaluation always uses separate chronological fits and can include later completed games. Review the report and prospective paper results before replacing `Models/forecast.json` and `Models/evaluation.json`. Training never auto-promotes candidates.

The builder matches teams by canonical name and uses a strictly earlier snapshot in the season, at most seven days old. Live inference requires yesterday's local snapshot or an NBA query ending yesterday. Rest uses recorded finals and recent increments in regular-season games played, capped at seven days. The model caps the rest feature at four. NBA regular-season cumulative stats freeze during the playoffs. Missing market rows, season openers without history, and unavailable snapshots reduce coverage.

### Data included in this revision

- `TeamData.sqlite` contains 4,601 daily tables through December 25, 2026. The refresh added 281 dates including the 2024 playoffs, the rest of 2025–26 and the current season.
- `OddsData.sqlite` reconciles the two 2023–24 tables and restores 768 additional games through June 13, 2026 from the repository's `2026/major` archive. All 554 overlapping games agreed on scores, both moneylines and the total. Older odds generally lack book identifiers and timestamps.
- The built-in scraper supplied 77 FanDuel finals for December 15–25, including all five on December 25. It returned no boards for October 20–December 14 or the missing late 2024 playoff date checked. No outside archive or imputed payout prices were used. Rerun the collector after games finish. A successful fetch does not guarantee a complete slate.
- `dataset_pregame` contains 17,866 games. The default fit uses 17,852 after excluding nine suspect price pairs and five December 25 finals beyond its cutoff. The latest eligible game was December 23. The totals fit excludes 182 more pushes. Older derived tables remain for reference and may contain same-day leakage.

## Optional injury forecast

Use the standard collector, dataset, training and prediction commands. This experimental CLI mode leaves the default forecast, website and legacy team models unchanged. It does not start a scheduled task. NBA injury data requires no API key.

For a new installation, prepare the standard pregame table first. The commands below cover the main afternoon report study. Review any quarantined games or missing reports. Both backfills preserve successful observations and signal partial coverage with a nonzero exit code.

```bash
python scripts/backfill_player_logs.py --first-year 2021 --last-year 2025
python -m src.Players.ingest --season 2026-27
python -m src.Process-Data.Get_Injury_Data --backfill
python -m src.Process-Data.Create_Games --injuries
python -m src.forecast.train --injuries
```

Use `--backfill --season 2025-26` to revisit a single season. The collector retains PDF bytes, publication and receipt times in `Data/player_observations.sqlite`. The injury builder joins the existing pregame rows to official reports using the schedule, date and NBA team IDs. It writes the covered rows' inputs to `dataset_injuries` in the same local player database. Training joins those features back to the standard team and price inputs. The candidate bundle, evaluation and predictions go to `Models/candidates/injuries/`. The standard `Models/forecast.json` remains the fallback. Rebuild both datasets and refit when updating training history.

For a daily run, refresh player logs alongside your normal team and odds updates. Refresh reports again before requesting prices. For postseason logs pass `--season-type Playoffs` to the player importer.

```bash
python -m src.Players.ingest --season 2026-27
python -m src.Process-Data.Get_Injury_Data
python main.py -odds=fanduel --injuries
python main.py -odds=fanduel --injuries --json
```

The collector reads official NBA injury PDFs and saves the daily lineup feed separately. Only the injury PDF and prior verified player logs affect this optional forecast. Both training and prediction use the same projected rotations, lost minutes, replacement creation, depth and three-point volume. A fixed-penalty logistic model uses home-minus-away differences for moneyline and sums for totals. The separate XGBoost minutes experiment remains offline.

Historical training uses the 4:30 pm Eastern publication slot with a 4:45 pm cutoff. Live predictions require publication and local receipt by the price observation, a report no older than 60 minutes, at least 30 minutes until tip, entries for both teams and usable earlier rotations. Live report times may differ from the training window. Unmatched players receive no adjustment. If coverage fails, the command labels the standard model and gives the reason in `injury_status`. An absent candidate bundle requires training first. Historical pricing time is unverified and improved game forecast accuracy is uncertain. Real-money output stays at PASS.

### Compare XGBoost and neural forecasts with player data

After the injury setup above, use Python 3.11 and the full dependencies. The offline comparison trains five-member probability and point-margin ensembles for each family. It prints results for team, player, injury and impact features, then compares averaging and calibration on matching games.

```bash
python -m pip install -r requirements.txt
python -m src.forecast.train --injuries --compare
cat Models/candidates/injuries/players/ensemble-stability.csv
cat Models/candidates/injuries/players/margin-evaluation.csv
```

The `players/` directory also contains `evaluation.csv` by season, `predictions.csv` with individual decisions and returns, `score-audit.csv` with label corrections, `movement.csv` with price coverage, and `models.json` with input order, calibration and training cutoffs. The trained weights stay local. [Read the results and limitations](docs/PLAYER_ACCURACY.md#ensemble-and-margin-backtest).

Use the [built-in collector and movement replay](docs/CAPTURE.md) to inspect changes between observed pregame quotes from the same book. The comparison excludes movement inputs that did not vary before each training cutoff. No scheduler starts automatically.

After refreshing player logs and injury reports, run either model or compare both at one price snapshot.

```bash
python main.py --injuries -xgb -odds=fanduel
python main.py --injuries -nn -odds=fanduel
python main.py --injuries -A -odds=fanduel --json
python main.py --injuries -A  # enter prices manually
```

With a newly trained bundle, covered games receive calibrated probabilities and the projected home margin in points for each requested family. When a valid paired spread is available at that book, the CLI also shows home cover, away cover and push probabilities. An uncovered game returns one standard forecast and a reason. Use `--injuries` alone for the logistic model. Without `--injuries`, the existing team-only flags retain their original behavior.

### Inspect both forecasts offline

With the pregame and injury tables prepared, run these from the repository root in the Python 3.11 environment with `requirements.txt` installed. No sportsbook feed or paper ledger is needed.

```bash
python -m unittest discover -s Tests -q
python -m src.forecast.train
python -m src.forecast.train --injuries
python - <<'PY'
import pandas as pd
for path in ["Data/Backtests/forecast", "Models/candidates/injuries"]:
    games = pd.read_csv(f"{path}/predictions.csv")
    bets = games[games.side != "pass"]
    print(f"{path} — {len(games)} games, {len(bets)} paper bets, {bets.units.sum():+.2f} units")
    print(bets[["Date", "Away", "Home", "home_probability", "side", "units"]].tail().to_string(index=False))
PY
```

The two samples differ in coverage. Use the paired report below to compare model changes on matching games. It reads the standard player database explicitly. The heat map combines those results with the player history study.

```bash
python scripts/player_accuracy.py
python scripts/report_accuracy.py --reports Data/player_observations.sqlite
python scripts/accuracy_heatmap.py
```

## Market comparison and historical backfill

With the full requirements installed, refit both families offline from the bundled 5,518-game snapshot. No downloads or player database are required. The live models and paper ledger stay unchanged.

The [lineup archive](Data/history/lineups.csv.gz) covers 24,643 validated games. The [coverage report](Data/history/lineups.source.json) lists the 202 exclusions. On the same 1,149 evaluation games, adding the expanded lineup inputs reduced simulated returns for both market-error models. The replay also refits each model without lineup features so you can check the difference directly.

```bash
python -m src.forecast.research --frozen
python scripts/market_heatmap.py --out Data/Backtests/market-replay --show
cat Data/Backtests/market-replay/earlier.csv
cat Data/Backtests/market-replay/stability.csv
```

See the [archive and backtest guide](docs/MARKET_STUDY.md) to recover NBA rotations, inspect the play-by-play audit, replay price changes, and compare the forecasts against the market. After the injury setup, omit `--frozen` to regenerate features from local archives. Groups with no training coverage drop out of fitting.

The [lineup study](docs/lineup-study/README.md) explains the changed bets and compares 112 configurations with the same pregame prices. Run the offline search and view the season-by-season profit heatmap with the full dependencies.

```bash
python -m src.forecast.lineup_study
python scripts/lineup_report.py --show
```

## Late reports and prospective validation

The [paired study and local trial guide](docs/closing-study/README.md) compares afternoon and evening injury reports, underdog calibration and two five-member ensembles. It includes the eight-book data audit, pregame starter checks and an optional foreground paper trial. The bundled historical prices lack verified observation times. Neither model showed consistent profitability.

```bash
python -m src.forecast.closing_study
python -m src.forecast.prospective freeze
python -m src.forecast.prospective status
```

### Why did late injuries hurt the neural network?

The [late injury analysis](docs/news-study/README.md) separates the effects of retraining, calibration and new reports. It compares 80 feature and hyperparameter combinations, then repeats the selected models with different random seeds. The interactive chart shows returns by season and how sensitive they are to the largest payout. View the bundled results without training.

```bash
python scripts/news_report.py --bundled --show
```

## Local player and model research

The [player accuracy study](docs/PLAYER_ACCURACY.md) adds opponent-adjusted possession ratings, player impact and form, historical afternoon injury reports, projected replacement minutes and an XGBoost minutes model. Its paired evaluation and heat maps compare each change with a fixed baseline on the same games.

The [player and schedule study](docs/MONEYLINE_STUDY.md) compares neural networks, XGBoost, ExtraTrees, logistic regression and blends across expanding seasons. It includes the NBA player backfill, two offline feature heat maps, simulated returns and limits on historical prices. Follow the [reproduction steps](docs/MONEYLINE_STUDY.md#reproduce-locally) with the full Python dependencies. This is a separate research pipeline. The CLI forecast and paper policy are unchanged.

## Optional team-only models

```bash
python -m pip install -r requirements.txt
python main.py -xgb -odds=fanduel
python main.py -nn -odds=fanduel
python main.py -A -odds=fanduel
python scripts/check_feature_alignment.py --dataset dataset_pregame

python -m src.Train-Models.XGBoost_Model_ML --trials 3
python -m src.Train-Models.XGBoost_Model_UO --trials 3
python -m src.Train-Models.NN_Model_ML --trials 3
python -m src.Train-Models.NN_Model_UO --trials 3
python -m src.Train-Models.Logistic_Regression_ML --trials 3
python -m src.Train-Models.Logistic_Regression_UO --trials 3
```

The XGBoost and neural network flags load retrained pairs in `Models/pregame/` via checksums and class mappings in `src/Utils/legacy_models.json`. They have a separate 1,791-game test tail starting March 4, 2025. Moneyline accuracy was 68.62% for XGBoost and 67.34% for the neural network. Three-class totals accuracy was 50.53% and 49.97%. Neural outputs are uncalibrated. The optional `-kc` diagnostic displays theoretical full Kelly percentages on these team-only runs. It ignores estimation uncertainty and concurrent exposure.

New team candidates and metadata go to `Models/candidates/`. Logistic runs only report metrics. Original models, including old calibration pickles, are historical references and are never discovered or loaded automatically.

## Offline data validation

Run the unit tests, including deterministic date coverage for every stored year:

```bash
python -m unittest discover -s Tests -v
```

Audit the SQLite databases before training:

```bash
python scripts/check_data_quality.py --dates-per-year 4 --report /tmp/nba-data-quality.json
# Optional: limit the derived datasets (all source odds seasons are still checked)
python scripts/check_data_quality.py --dataset dataset_pregame
# Run the same strict gate through unittest
NBA_VALIDATE_STORED_DATA=1 python -m unittest Tests.test_historical_data_quality -v
```

The audit opens all databases read-only. It screens **all game rows** in the
canonical odds tables and selected datasets, then selects four distinct game dates
spread from the beginning to the end of **every calendar year** (all available
dates if fewer than four exist). Historical odds tables with unconverted dates
are superseded by their `_new` versions using the dataset builder's precedence.
The JSON report records the exact dates, sources, row positions, and findings.

Checks include finite numeric features, parseable dates, duplicate matchups,
score/margin consistency, winner and UNDER/OVER/PUSH labels, positive integer
rest days, 30 distinct teams, shooting/rebounding arithmetic, records, percentages,
and ranks. Sampled dataset rows are compared with source odds and named team
snapshot rows. Game-day GP increases matching training features flag potential
postgame information leakage. This detects suspicious cutoffs; it does not certify
the exact timestamp at which a snapshot was available.

Combined scores outside 120–400 and totals outside 120–350 are **review thresholds**,
not automatic corrections or proof that a historical result is impossible.
Consistency between local sources also cannot establish independent factual
accuracy; flagged rows should be checked against an authoritative game record.

Exit status is 0 for no findings, 1 for findings, and 2 for an audit/configuration
failure. The current committed databases contain known anomalies, so the strict
audit currently returns 1. The strict unittest gate is opt-in so ordinary code
tests can run while data is being repaired; it has no allowlist for existing bad
rows. No checks rewrite or silently discard source data.

## Contributing

Contributions are welcome. If you change model behavior or data pipelines, add a note in the README and update any related scripts or docs.
