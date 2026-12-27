# NBA forecast changes in PR #532

Compared with [master at 61ab6c6d](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/tree/61ab6c6df9145d6e6112a7da80da1d0d25c0731f). This branch combines #527–531 and the fixes from integration testing.

**The default forecast now starts from the sportsbook's price.** Each book gets a separate probability for each game. The training data uses team statistics available before the game date. The ordinary CLI and Flask board share that calculation. Training, injury models, recording and the New York worker are separate, opt-in paths.

## What changes when you run it

| Step | `master` | #532 |
| --- | --- | --- |
| Choose the model | Select XGBoost, neural network or both. Flask runs XGBoost. | Regularized logistic regression runs by default. The team-only XGBoost and neural flags remain available. |
| Find today's games | One SBR sportsbook per CLI call or a mobile NBA feed for manual entry. Season URLs and schedule paths are hard-coded. | Resolve the season and Eastern game day from configuration. Check each game against the UTC schedule, including tips after midnight UTC. Manual entry uses that schedule. |
| Get the prices | SBR supplies moneylines and totals. An empty spread table can hide the entire slate. | DraftKings via ESPN. FanDuel and BetMGM via one Covers board. Each book needs both of its own moneylines. Missing totals leave win estimates available. |
| Identify the teams | The live code looks up team rows by integer position. | Match canonical team names, preserve home and away, and check the actual scheduled time. The player and verified-history paths use franchise IDs. |
| Construct team inputs | Read current cumulative stats. The historical builder requested the game date itself. Live rest used the schedule. | Use earlier snapshots and prior results. Rest also considers changes in games played, including unpriced games. The verified research path uses a separate appearance calendar. |
| Estimate the winner | Team statistics and rest predict the winner. The offered moneyline enters the expected-value calculation afterward. | Start from the two-sided price after removing the book's margin. Adjust the log odds with team performance and rest. Use that same book's price to estimate the return. |
| Estimate the total | Team model classifies under, over or push. A nonzero winning class could print as over. | The default reports the probability of going over the posted line conditional on no push. The optional team-only runners distinguish all three outcomes. |
| Show results | Flask starts three CLI subprocesses, parses formatted output and caches it. | Flask calls the shared forecast function once. The CLI can group three books by game or emit JSON. Missing books are labeled. Responses use no-store caching. |
| Track results | Expected value and optional Kelly sizing. | Default real-money decision stays PASS. An optional local paper ledger settles simulated tickets. Kelly remains a legacy diagnostic. No order execution. |

[Old CLI](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/blob/61ab6c6df9145d6e6112a7da80da1d0d25c0731f/main.py) · [New CLI](../main.py) · [Shared forecast](../src/forecast/live.py) · [Flask board](../Flask/app.py)

## The historical data

| Tracked data | `master` | #532 | How it changed |
| --- | ---: | ---: | --- |
| Team snapshots | 4,320 dates to Jan 7, 2026 | 4,601 dates to Dec 25, 2026 | 281 additional dates of NBA team statistics |
| Selected odds and scores | 23,552 rows in 19 seasons | 24,458 rows in 20 seasons | 906 additional rows after choosing one table per season |
| 2023–24 odds | 1,195 | 1,256 | Reconciled overlapping season tables |
| 2025–26 odds | 554 | 1,322 | Restored 768 from the repository's earlier archive. All 554 overlapping scores, moneylines and totals matched. |
| 2026–27 odds | No season table | 77 completed games | FanDuel via the earlier scraper, Dec 15–25 only |
| Game feature table | 16,969 rows in `dataset_2012-26` | 17,866 rows in a new `dataset_pregame` | Four existing legacy tables retained. The new table covers Nov 2, 2012 through Dec 25, 2026. |

The current season still has a gap. Of 431 scheduled matchups through December 25, 354 before December 15 lack priced finals in the selected odds table. The current display cannot recreate old, timestamped pregame prices. No December 26 priced finals entered this training run.

**Why the date matters.** For Dallas–San Antonio on October 24, 2024, the old training row included one game played for both teams, scoring averages of 120 and 109 and point differentials of +11 and −11. The target was a 229-point Dallas win. Those inputs already contained the answer. Neither team had earlier season statistics, so the new builder excludes that opener. All 17,866 new rows have a snapshot date earlier than the game. A historical snapshot date alone cannot prove its original publication time.

### Where the data comes from

- [Team collector](../src/Process-Data/Get_Data.py) reads NBA team statistics by season and date into `Data/TeamData.sqlite`. Live forecasting needs yesterday's data and requests a snapshot ending yesterday if the local table is absent. The [historical builder](../src/Process-Data/Create_Games.py) allows an earlier same-season table up to seven days old.
- [Odds collector](../src/Process-Data/Get_Odds_Data.py) collects priced finals into `Data/OddsData.sqlite`. The builder joins games by date and canonical opponents, keeping the result separate from model inputs. The default fit used 17,852 games through Dec 23 after nine bad price pairs and five later games were excluded. Totals excluded 182 pushes.
- [NBA player and report tools](../src/Players) ingest game logs, finals, official injury PDFs and daily lineup information. Local records retain publication and receipt times. Historical reports can be backfilled and therefore do not demonstrate live receipt. Optional player research studies projected minutes, form, lineup combinations, replacement roles and possession-based impact.
- The repository adds a [historical schedule](../Data/nba-history-UTC.csv), a [5,518-game study file](../Data/market-study.csv.gz) and [compressed research inputs](../Data/history) for lineups, active units, injuries and prices. Untimed lines stay outside verified pregame return claims.
- The player, observed-market, NY and paper SQLite databases are private. Git also excludes local backtests and candidate weights. A fresh checkout includes the standard model and the team-only models. Reproducing every research run requires the corresponding local evidence.

## How a forecast is calculated

1. [ESPN](../src/DataProviders/EspnOddsProvider.py) supplies DraftKings prices. [Covers](../src/DataProviders/CoversOddsProvider.py) supplies the other two books. These are public displays. Each source has its own receipt time. A supported feed must match the teams and tip in the local calendar. The code skips games already started and rejects missing, mismatched or explicitly suspended sides. A failed request can fall back to SBR for the same book. A rejected market on a retrieved board stays unavailable.
2. **Remove the bookmaker margin.** Convert each American moneyline to an implied probability, then divide each by the pair's sum. For a hypothetical home price of −150 and away price of +130, the raw probabilities are 60.0% and 43.5%. Normalizing gives the home team about 58.0%.
3. **Adjust that starting point.** The [moneyline features](../src/forecast/features.py) include favorite strength, scoring margin and win rate weighted by games played, effective shooting, turnovers, offensive rebounds, free throws, rest and back-to-backs. [The model](../src/forecast/model.py) fits a regularized adjustment to the starting log odds. One game can have three different estimates because the three starting prices differ. They share the same team data and model weights.
4. **Price the total separately.** Posted total, combined scoring relative to the line, pace, three-point shot mix, fatigue and matchup imbalance drive a second model. Spreads are displayed in structured data and used by optional margin models. They do not determine the default winner.
5. **Check freshness again after inference.** A local receipt expires after two minutes. Provider timestamps expire after five minutes. Covers reports its board update minute, while ESPN has no equivalent sportsbook timestamp. Neither establishes a current offer for a particular New York account. The two sources may refresh at different times.

The [optional team-only runners](../src/Utils/legacy_models.py) now load specific files, hashes, class mappings and calibration metadata. Previously XGBoost favored file recency, while the neural loader favored accuracy embedded in the filename. The PR also fixes a totals column-order mismatch. XGBoost expects the line before the two rest columns and Keras expects it last. Their 106 moneyline and 107 totals inputs remain separate from the default approach.

## What is experimental

| Work included | Purpose and limits |
| --- | --- |
| #527 · Forecasts and collection | Shared live predictions, time-aware evaluation, paper results and optional multi-book observations at six pre-tip windows. [Capture guide](CAPTURE.md) |
| #528 · Players and availability | Optional injury calculations and five-member XGBoost and neural ensembles. Live reports require both teams, usable earlier rotations, a report at most one hour old and at least 30 minutes to tip. Uncovered games fall back to the standard forecast with a reason. [Player study](PLAYER_ACCURACY.md) |
| #529 · Baseline | Checksums, model and decision fingerprints, offline replay and [source permissions](data-sources.json). The separate strict audit still reports 599 flags in original records. [Baseline](BASELINE.md) |
| #530 · Verified v2 | Reconciles finals against player records, reconstructs rest and checks cumulative statistics. Of 17,857 usable priced games, 17,732 pass. Rest changes on 13,317 games. Ten scores or margins change, flipping three totals and zero winners. The audit accounts for 497 resolved, 82 quarantined and 20 excluded flags. The original evidence remains intact. [Phase 2](PHASE_2.md) |
| #531 · NY moneylines | A separate opt-in worker for PropLine and The Odds API, with quota accounting, receipt history, cutoff replay and a private local `/ny` board. Its refresh reads stored observations only. No keys were used for this review. [Phase 3](PHASE_3.md) |

The keyless three-book comparison is for on-demand forecasting. The historical collector and automatic single-book `--record` still use SBR. Missing SBR prices can prevent a paper observation. The first-observation ledger records passes and uses a one-unit simulation at a 2% estimated-return threshold. It settles only after tip against a matching valid final. The separate registered 110-game trial remains frozen.

## Model refresh and interpretation

The new [offline trainer](../src/forecast/refresh.py) tested 100 distinct parameter configurations per family, prediction target and input set. Four families × two targets × two input sets produced **1,600 candidate evaluations and 16 saved winners**. The standard run had 17,732 verified games. The injury-aware subset covered 5,474. Training excludes pushes for the binary totals target, leaving 17,550 and 5,434 games respectively.

For every configuration, the trainer fits earlier seasons and predicts the next one across 2022–23, 2023–24 and 2024–25. It selects the lowest pooled validation log loss within each family. Only then does it evaluate on 2025–26 and partial 2026–27. Each seasonal evaluation uses only earlier results. Final weights are refit through Dec 25 and checked by reloading them. The evaluation seasons have appeared in earlier research, so they are historical comparisons, with only 76 current-season games in the standard evaluation.

**Later-season log loss** measures the quality of estimated probabilities. Lower is better. Each column uses the same games for every model in that column. The injury subset is a different sample and cannot establish the value of injury inputs by comparing across columns.

| Model | Standard win, 1,355 games | Standard total | Injury subset win, 1,135 games | Injury subset total |
| --- | ---: | ---: | ---: | ---: |
| No-vig moneyline or 50% total | 0.577948 | 0.693147 | 0.570952 | 0.693147 |
| Current PR v1 on those games | 0.578254 | 0.693036 | 0.571429 | 0.692965 |
| Logistic regression | 0.578464 | 0.692717 | 0.570963 | 0.691918 |
| XGBoost | 0.578637 | 0.692387 | 0.570933 | 0.693521 |
| Neural network | 0.578137 | 0.692911 | 0.571099 | 0.693181 |
| ExtraTrees | 0.577908 | 0.692054 | 0.570830 | 0.693236 |

**Keep v1 as the default.** The validation leaders on standard inputs were neural for moneyline and ExtraTrees for totals. ExtraTrees had the lowest later-season loss on both standard tasks, but the moneyline gap to the market was just 0.000040. For all 16 comparisons against v1, 95% intervals for the change in log loss included zero when resampling complete game dates together (5,000 draws, seed 42). Earlier prices lack verified receipt times. These results establish neither a dependable advantage nor an expected trading return. The v1 rows here refer to the PR's default model. No clean, paired accuracy gain against the original master models has been established.

## Run and reproduce

From the project root with Python 3.11 and the forecast dependencies installed, use the following commands.

```bash
python main.py -odds=all
python main.py -odds=all --json
python -m flask --app Flask.app run
```

For individual books, replace `all` with `draftkings`, `fanduel` or `betmgm`. Without a book, the CLI prompts for manual prices. For the optional team-only models, choose one book and add `-xgb`, `-nn` or `-A`.

The private experiments require the full dependencies, verified finals and, for the second run, a prepared historical injury table. Use new directory names for each run. The standard forecast and Flask board never load these outputs automatically.

```bash
python -m src.forecast.baseline check
python -m src.forecast.repair verified-run
python -m src.forecast.refresh verified-run standard-search
python -m src.forecast.refresh verified-run injury-search --injuries
```

Each new directory under `Models/candidates/` contains a report, all trial scores, later-season predictions, model files and reload checks. [The README](../README.md) covers installation, optional player data and the paper ledger.
