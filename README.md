# NBA Sports Betting Using Machine Learning

Predict NBA moneylines and totals with the bundled XGBoost and neural network models. Run predictions in a terminal or browse three sportsbooks in Flask. The repository also includes historical data collection, dataset builders and a logistic regression baseline.

**For new evaluations, use [the pregame dataset](#build-a-pregame-dataset).** The original training tables include game-day statistics that can reveal the outcome. The shipped models and historical screenshots remain available for compatibility. Their reported scores do not establish future accuracy.

## Setup

Use Python 3.11. The [requirements](requirements.txt) include TensorFlow and Keras 2.14, XGBoost 2.0 and scikit-learn 1.3.1. Run these commands from the repository root in a POSIX shell.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_feature_alignment.py
```

The last command works offline and reports the four selected models. Expect 106 moneyline and 107 totals inputs. [ColabNotebook.ipynb](ColabNotebook.ipynb) creates a separate checkout of the published default branch and environment each time setup runs.

## Today's games

```bash
python main.py -xgb -odds=fanduel
python main.py -nn -odds=draftkings
python main.py -A -kc
```

- Use `-xgb`, `-nn` or `-A` for both, with XGBoost first. Without a model flag the CLI still collects the slate.
- The supported book names are `fanduel`, `draftkings`, `betmgm`, `pointsbet`, `caesars`, `wynn` and `bet_rivers_ny`. Availability depends on the provider.
- Omit `-odds` for manual entry. An empty provider response also enables manual entry. Enter the total, home American price and away American price in that order. If the live scoreboard fails, the CLI uses the local UTC schedule to find games for the US Eastern date. Live team stats are still required.
- A missing total skips the totals prediction. A missing or invalid moneyline leaves that side's expected value (EV) unavailable. EV is per 100 units. `-kc` adds the Kelly percentage of bankroll.
- Totals can be UNDER, OVER or PUSH. XGBoost now places the total before both rest columns, matching training. The neural network places it last. XGBoost applies the matching calibration when available. To compare raw XGBoost probabilities, add `--raw`. Both modes use the corrected input order.

The `[live]` section of [config.toml](config.toml) sets the season, provider URLs and schedule under `Data/`. Update those settings and the schedule file together when changing seasons. Collection and dataset building use separate season lists.

## Flask board

```bash
python -m flask --app Flask.app run
```

The original `cd Flask` followed by `flask --debug run` also works for development. Open the local address Flask prints. FanDuel supplies the matchups and ordering. The board shows FanDuel, DraftKings and BetMGM data when available. It caches each book in rounded ten-minute intervals and never prompts for manual prices.

The board runs without credentials. For team rosters and player profiles, set `RAPIDAPI_KEY` in the server environment before starting Flask. Keep the key out of source control. The profile endpoint retains the Tank01 season parameter `2024` and shows up to ten recent game IDs. The accuracy fields show **Unavailable** because the historical percentages could not be tied to a verified evaluation period.

<details>
<summary>Historical terminal and board screenshots</summary>

![Earlier terminal output](Screenshots/output.png)
![Earlier Flask board](Screenshots/Flask-App.png)

</details>

## Build a pregame dataset

The bundled SQLite sources work offline. This example creates an isolated database and report. Keep the same shell for the training examples so `$work` points to the same directory.

```bash
work=$(mktemp -d)
python -m src.Process-Data.Create_Games --pregame \
  --output "$work/games.sqlite" --odds-report "$work/odds.csv"
python scripts/check_feature_alignment.py \
  --database "$work/games.sqlite" --dataset dataset_pregame_v1
```

The builder uses an earlier team snapshot from the same season and records `SnapshotDate`. It matches teams by name and reconciles odds by date, home and away. The report lists supplemental games and flags disagreements, invalid rows, suspect final totals and teams appearing twice on one day. Use a new report filename on each run. Games without a usable earlier snapshot are skipped separately. The archive lacks price capture times, so only the team statistics have a verified pregame date.

To reproduce the legacy table in the same isolated database, run `python -m src.Process-Data.Create_Games --output "$work/games.sqlite"`. Omitting `--output` writes the selected table into `Data/dataset.sqlite`, replacing it if present. The builder accepts `--config`, `--odds-db` and `--teams-db` for alternative inputs.

## Train models

These examples run one trial per task and keep the results outside the folders used by the live runners. Increase `--trials` to search more configurations.

```bash
(
  cd src/Train-Models
  python -m XGBoost_Model_ML --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --model-dir "$work/models"
  python -m XGBoost_Model_UO --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --model-dir "$work/models"
  python -m NN_Model_ML --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --model-dir "$work/models"
  python -m NN_Model_UO --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --model-dir "$work/models"
  python -m Logistic_Regression_ML --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --seed 2
  python -m Logistic_Regression_UO --database "$work/games.sqlite" --dataset dataset_pregame_v1 --trials 1 --seed 2
)
```

All six commands accept `--seed`. Pregame splits keep each date together. Neural networks and logistic regression learn missing-value replacements from the training split. Use `--help` on any command for its full options.

| Family | Default table in `Data/dataset.sqlite` | Other options | Default output |
| --- | --- | --- | --- |
| XGBoost | `dataset_2012-26` | `--splits`, `--calibration` | `Models/XGBoost_Models/XGBoost_*%_ML*.json` or `*_UO*.json` |
| Neural network | `dataset_2012-24_new` | `--val-size`, `--test-size` | `Models/Trained-Model-ML-*.keras` or `Trained-Model-OU-*.keras` |
| Logistic regression | Prefers `dataset_2012-26_new` and announces a fallback to `dataset_2012-26` when absent | `--splits`, `--calibration` | Terminal report only |

Calibration accepts `sigmoid`, `isotonic` or `none`. An explicitly requested missing table produces an error listing available tables. Saved names include accuracy and training parameters. Pregame names include `_pregame_v1`. A repeated fit gets a new name.

Keep each trusted model with its `.features.txt` file and the corresponding `.medians.txt` (NN) or `_calibration.pkl` (calibrated XGBoost). Only load artifacts from sources you trust. The XGBoost runner chooses the newest JSON in its default directory, breaking ties by accuracy. The NN runner searches `Models/` and `Models/NN_Models/` for model directories, `.keras` and `.h5` files, ranking accuracy before modification time.

## Update historical data

These commands use the network and **write to the local SQLite files**. Back up local changes before updating. The normal collectors look for new dates in the current season through today. The last command rebuilds the legacy table.

```bash
(
  cd src/Process-Data
  python -m Get_Data
  python -m Get_Odds_Data
  python -m Create_Games
)
```

Use `--backfill` to check missing dates through yesterday. Omit `--season` to check all configured seasons. Odds backfill can also recheck partially collected days and append missing games.

```bash
(
  cd src/Process-Data
  python -m Get_Data --backfill --season 2025-26
  python -m Get_Odds_Data --backfill --season 2025-26 --sportsbook fanduel --include-partial
)
```

For older season-MMDD tables, `python -m Add_Days_Rest` and `python -m Fix_Odds_Date_Format` in `src/Process-Data` check the selected source tables first. By default they independently create `Data/OddsData.rest.sqlite` and `Data/OddsData.dates.sqlite`. Use `--datasets` for a comma-separated list, `--database` to choose the source, and `--output` for a new copy. Only `--in-place` replaces the input database. The two commands retain different year rules for the interrupted 2019–20 season.

## Tests and maintenance

```bash
python -m unittest discover -s Tests -v
python scripts/check_feature_alignment.py
node --check Flask/static/app.js
```

The tests use local models and fixtures. The checker also accepts `--latest`, explicit model paths, `--frame-ml` and `--frame-uo` CSV files, or interactive `--use-live`. With both families selected, CSV headers follow live order with the total last. Use `--family xgb` for the XGBoost matrix order.

Command wrappers delegate to [processing](src/processing) and [training](src/training). The CLI and Flask share [predictions](src/Predict) and [ordered feature names](src/Utils/features.py). When changing a pipeline, add a regression test and document any output differences. See the [cleanup checklist and verification results](docs/MASTER_CLEANUP_TODO.md) for the original review, compatibility checks and historical model limitations.
