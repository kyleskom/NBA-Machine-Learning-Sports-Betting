# Master cleanup checklist and verification

The code changes for all 38 review items are on `codex/master-cleanup`, based on `61ab6c6d`. The [README](../README.md) has the current commands. The original review below preserves the evidence and references for each change.

- [ ] **RapidAPI account owner** — Revoke or rotate the previously committed key if it is still active. Provide a replacement through the server's `RAPIDAPI_KEY` environment variable for roster and player requests. The old value is absent from the branch's tracked files but remains in Git history. No account changes were made and the old key was never sent to the provider.

## Verification on the cleanup branch

| Area | Result |
| --- | --- |
| Setup and tests | A fresh Python 3.11.18 environment passed `pip check`. Both unittest discovery commands found and passed 78 tests. The CI workflow requires a nonzero count, checks feature alignment and runs Node's JavaScript syntax check. Checks ran locally. |
| Compatibility | All 11 original data and training commands support help, direct imports from their directories and module execution. Both Flask launch locations expose the same three application routes. The shipped databases, schedules, model files and screenshots are unchanged. |
| Notebook | Two installations from a local clone of the branch passed dependency checks and CLI help. The unrelated file in the test directory survived. The notebook itself follows the published default branch. Hosted Colab was not tested. |
| Data | A temporary rebuild of `dataset_2012-26` matched the shipped SQLite schema and every value in row order. It contains 16,969 games, 116 columns and 182 pushes. Repeating the README builds reproduced both tables and a byte-identical odds report. The repair commands ran on copies covering 16 historical tables. |
| Training | Compared the six legacy feature matrices and labels against master on all 16,969 rows. Checked seeded sampling, solver settings, class weights, split boundaries, imputation, callbacks and saved filenames. All six commands completed two independent one-trial runs on the full pregame table, including the README examples in a clean export. |
| Saved models | The checker reported 106 moneyline and 107 totals inputs for both shipped and newly trained models. All four new artifacts reloaded in a fresh process and returned finite probabilities summing to one on 150 games each. Both new XGBoost calibrators changed raw scores. Trial artifacts stayed outside the live model directories. |
| CLI and web | Offline tests covered both models, all CLI modes, manual inputs, missing lines, both winners, pushes, all three board books, caching and the player API. Browser checks used fixtures at 1280, 981, 980, 721, 720, 390 and 320 pixels, including delayed responses, modal changes and failure states. |
| External services | The public team stats endpoint returned 30 teams and 54 columns. The scoreboard returned HTTP 403 and the sportsbook feed supplied no usable live prices. The local schedule fallback and both model families ran with live stats and synthetic prices. Tank01 responses were simulated. |

### Differences that affect results

- **Team statistics.** The optional `dataset_pregame_v1` uses a strictly earlier snapshot in the same season. It has 16,895 games, 115 columns and 180 pushes in this archive. Each snapshot was one day earlier, with no missing values. This check cannot establish when historical odds were captured or verify every archived final score. The original table remains the default legacy build.
- **Historical odds.** Before season and snapshot filtering, the report found 17,188 preferred games and 61 supplements. It flagged 26 conflicts, seven invalid records, two same-day Lakers matchups and a 22-point final. The pregame builder excludes those flagged games. The 120–400 combined-score bounds are review criteria for this archive. Legacy selection still uses the original source priority.
- **Evaluation.** A chronological comparison used 16,834 unique matchups with identical scores, winners, lines and cover labels. An unweighted, standardized L2 logistic regression trained on 16,296 games before October 1, 2025 and scored the remaining 538 games. Moneyline log loss was 0.5605 with game-day stats and 0.6236 with earlier stats. Totals loss was 0.6955 and 0.7040 respectively. The holdout contained no pushes. This comparison illustrates why game-day evaluations can look optimistic. It does not measure prospective performance.
- **Totals input order.** The trainer at `8e36b0b7` and the bundled booster's split thresholds agree. Feature 104 split at totals of 179–241, while 105 and 106 split at rest values of 2–7. XGBoost now uses line, home rest, away rest. NN retains home rest, away rest, line. The raw XGBoost class changed on 5,843 rows when isolating this correction.
- **Calibration.** The original companion files relied on `__main__.BoosterWrapper`. A separate process verified each archived pair and compared its predictions against [the stored sigmoid parameters](../src/Predict/calibration.py). The outputs matched on all 16,969 games for each task. The runner checks both file hashes before using those parameters. New calibrators use the importable training class. With the corrected order fixed, calibration changed 1,515 moneyline and 8,472 totals picks compared with raw probabilities. Mean absolute home EV changed by 10.085 units per 100 at a synthetic −110 price. Use `--raw` to isolate this effect.
- **Presentation.** Predictions retain home and away independently of the winner. Missing markets stay unavailable, and class 2 displays as PUSH. The board keeps both accuracy fields marked unavailable because the previous percentages lacked a verifiable model and evaluation period. Roster and profile requests retain their original parameter conventions.
- **Training limits.** Single-trial runs exercise the workflow. They do not replace the shipped models or establish new performance claims. The two-fold smoke run's totals logistic model predicted no pushes, so scikit-learn reported undefined precision for that class. Some reduced L1 trials reached the solver iteration limit. The full pregame logistic checks used seed 2 for L2.

## Original review of master

Reviewed [master at 61ab6c6d](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/tree/61ab6c6df9145d6e6112a7da80da1d0d25c0731f). Local and remote tips matched. Paths, line numbers, observations and proposed steps below describe that snapshot. The checkmarks record work completed on the cleanup branch. The review covered all 29 Python files, including five test modules, all three templates, JavaScript, CSS, the Colab notebook, configuration, dependency pins and documented commands. The bundled databases, schedules and model files were checked against their readers.

Two findings make before/after comparisons especially important. In 537 of the 540 rows from 2025–26, changes in team win counts revealed the result. Reordering the last three XGBoost totals inputs changed the predicted class on 5,843 of 16,969 rows. Neither count measures forecasting accuracy. See [separate fixes](#separate-fixes-that-change-behavior) and [reproduction code](#reproduce-the-two-model-checks).

## P0 · Address these independently

- [x] **Remove the embedded API credential from the application.** `Flask/app.py:74–85,152–174` embeds the same RapidAPI key twice. See the separate owner action above for rotation. Read the replacement from server configuration in one client, only when a roster or profile is requested. Check that the board works without a key, both detail routes work with a stubbed client, and errors never include the secret. The key was neither used nor tested. [GitHub guidance on exposed credentials](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)
- [x] **Make Colab safe to rerun.** `ColabNotebook.ipynb:29–42,62` deletes the project directory and runs a wildcard removal in the working directory before cloning. Clone into a dedicated new directory, run commands there and reuse the tested dependency list. The notebook pins `sbrscrape` 0.0.10 while `requirements.txt:3` pins 0.0.12. Run setup twice in a disposable runtime with an unrelated file present. Verify that file survives and retain the XGBoost/FanDuel example.

## P1 · Record the behavior that cleanup must preserve

| Check on master | Observed baseline |
| --- | --- |
| Python 3.11.18, `python -m unittest discover -s Tests -v` | 32 passed. Plain `python -m unittest discover` ran zero tests. `Tests/test_create_games.py:108` emitted an unclosed-file warning. |
| Rebuild `dataset_2012-26` to a temporary database | Same schema and values in row order as the shipped table. 16,969 rows, 116 columns, 182 pushes. The builder reported missing 2026–27 odds and continued. |
| Run all six trainers’ `prepare_data` on three rows of that table | 106 moneyline inputs and 107 totals inputs. Both shipped model families expect those widths. |
| Run `python scripts/check_feature_alignment.py` | Default table `dataset_2012-26_new` is absent. With `--dataset dataset_2012-26`, it reports 108/109 because it keeps `index` and `index.1`. |
| Command and UI smoke checks | Help worked for the main CLI, six trainers, both collectors and the rest utility. The documented `Create_Games` working directory failed to resolve `src`. Mocked board renders returned HTTP 200. Standalone and embedded JavaScript passed syntax checks. |

The checks used an isolated export, local artifacts and stubbed inputs. They did not contact live data providers, run the notebook, retrain models, deserialize the bundled pickle files or exercise a browser.

- [x] **Make test discovery reliable.** Document the explicit command above and run it in CI. Fail on zero discovered tests. Close the TOML writer with a context manager. Replace the manual save/restore block in `Tests/test_create_games.py:89–119` with scoped patches or injected paths. Limit the fallback `sbrscrape` stub in `Tests/test_get_odds_data.py:13–28` to the test import that needs it.
- [x] **Protect the math in two small test tables.** Give the numbered examples in `Tests/test_expected_value.py` and `Tests/test_kelly_criterion.py` descriptive case names. Retain all 13 examples. `src/Utils/Expected_Value.py:1–11` calculates expected value (EV) per 100 units, while `Kelly_Criterion.py:1–17` rounds the payout ratio before calculating a percentage with a zero floor. Preserve the rounding sequence and units.
- [x] **Add an offline prediction fixture.** Use two distinct matchups, both winning sides, positive and negative prices, a tied probability, over, under and push. Stub the clock, provider, input prompts and both model outputs. Capture the feature rows, unrounded probabilities and terminal text separately for `-xgb`, `-nn`, `-A` and `-kc`. Include a no-model invocation. Assert which team each price, confidence and expected value belongs to.
- [x] **Protect stored data and model compatibility.** Use a tiny SQLite fixture for normal tests and the full temporary rebuild before changing the builder. Compare column order, types, row order, labels, rest and missing values. Test artifact selection with competing filenames and modification times, missing files, and a trusted test calibrator loaded in a fresh process. Never write into the shipped data or model directories during tests.
- [x] **Add integration tests at the CLI and web boundary.** With a fixed slate, check all three books, one absent matchup, an empty board, cache rollover, roster and player success/error responses. Mark the failures listed below as known defects with tests for the intended result. Avoid turning accidental failures into permanent requirements.

## P2 · Remove duplication in small, reviewable changes

### 1. Keep six training commands and maintain three trainers

Each row below describes a pair under `src/Train-Models/`. The counts compare identical, ordered nonblank lines in the moneyline (`_ML.py`) and totals (`_UO.py`) files. Keep each filename as a thin command wrapper. Pass the target, class labels and differing options into one function per family.

| Pair | Matching lines / ML / UO | Differences to preserve |
| --- | --- | --- |
| `Logistic_Regression_*` | 137 / 145 / 146 | Totals retain `OU`, use three labels, multinomial mode, L1 `saga` and 4,000 iterations. Moneyline uses L1 `liblinear` and 3,000. Both use L2 `lbfgs`, scaling, balanced weights and printed reports. |
| `NN_Model_*` | 160 / 167 / 168 | Totals move `OU` last before row normalization. Keep 2/3 outputs, validation and test sizes, callbacks, temporary filenames and the `ML`/`OU` saved-name convention. |
| `XGBoost_Model_*` | 201 / 206 / 205 | Keep the table's column order, 2/3 classes, weights, walk-forward folds, early stopping, calibration modes and `ML`/`UO` JSON and calibration filenames. |

- [x] **Start with logistic regression.** Share the estimator builder between trials and the final fit (`Logistic_Regression_ML.py:108–159` and its totals counterpart). Test both penalty choices, solver settings and report fields. It currently saves no model.
- [x] **Consolidate the NN pair next.** Share sampling, network creation, callbacks and saving (`NN_Model_ML.py:67–190`). Test seeded samples, output sizes, split indices, filename formatting and cleanup of temporary files on a successful run.
- [x] **Consolidate XGBoost after testing artifact loading.** Share the training and evaluation flow (`XGBoost_Model_ML.py:67–246`). Test sampled parameters and round counts, per-fold weights, class order, calibration off/on and a fresh-process round trip. Handle existing calibration files as described below.
- [x] **Share only the common preparation steps.** Extract SQLite loading, date conversion/sort, split boundaries and filename number formatting where identical. Keep model-specific feature selection, missing-value handling and normalization visible. Compare exact prepared arrays and labels on the same rows across all six commands. Preserve flags, defaults and seed order. Avoid one training loop full of model switches.

### 2. Keep a game and its inputs together

- [x] **Separate fetching, prompting and feature construction.** `main.py:24–82,89–162` creates five parallel outputs and passes the original game list separately. Build one ordered collection of accepted games with named home, away, total and price fields. Derive both matrices and result labels from that collection. Keep the old call signatures as adapters while migrating the runners and alignment script. Verify the prompt order (total, home, away), sportsbook order and both Clippers spellings.
- [x] **Simplify provider and CLI setup.** `src/DataProviders/SbrOddsProvider.py:4–45` fetches during construction and repeats three book lookups. Separate the response parser, use a fixture scoreboard and preserve `None` for a missing book. Keep the `home:away` key at this boundary. In `main.py:89–114` the first key is reconstructed from the same mapping it checks. Prove that invariant before simplifying the branch. Preserve the empty-provider fallback, all seven documented books and the existing flags. Load TensorFlow only for NN use and manage terminal colors once per invocation.
- [x] **Return predictions before formatting.** `src/Predict/NN_Runner.py:63–147` has four print branches and two counters. `XGBoost_Runner.py:68–183` repeats EV and Kelly formatting. Convert each backend's output to one probability vector per game and task. Share class lookup, EV and stake calculations, keeping raw probabilities until display. Preserve XGBoost winner-first text, NN home-first text, colors, headers, rounding and XGBoost-before-NN order for `-A`. Leave the two short math modules independently testable.
- [x] **Make model selection explicit.** `NN_Runner.py:14–60` searches two directories for saved-model directories, `.keras` and `.h5`, ranking valid accuracy before modification time. `XGBoost_Runner.py:15–65` ranks modification time first and pairs calibration by stem. Keep both policies, missing-model errors and lazy reuse. Test ties and malformed scores. Make the checker show which artifact each runner would choose while retaining explicit path overrides and its latest-file scan.

### 3. Separate the web board from terminal output

- [x] **Give Flask structured results.** `Flask/app.py:8–69` starts a process for each uncached book and repeatedly searches printed lines with three regular expressions. Read the named prediction results from step 2. Use a direct function call or keep process isolation with a structured response. Use one ordered book list and one cache keyed by book and the existing rounded 600-second bucket. Compare rendered cards before switching. Ensure a long-lived process sees replacement models on refresh, as a fresh CLI process would.
- [x] **Compute each card once.** `Flask/templates/index.html:14–15,135–234` derives the lean in Jinja and duplicates the two team rows. Prepare the lean, team slugs and ordered sides in Python. Render one Jinja macro twice. Keep FanDuel as the source of matchups and order, then show FanDuel, DraftKings and BetMGM cards. Test missing books, positive price signs, zero EV versus absent EV, bars and modal targets.
- [x] **Isolate the roster and profile client.** `Flask/app.py:74–253` duplicates headers, request handling and player mapping. Share the request code and common fields. Preserve URLs, team abbreviations, JSON names, the roster injury string, profile injury details, the current 2024 season parameter and the ten newest game IDs. Stub success, unknown teams, missing fields and failed requests. Review any change to the requested season separately.
- [x] **Move modal behavior into static JavaScript.** `team_modal.html:36–127` and `player_modal.html:57–159` mix markup, requests and state. Bind each handler to its own modal, pass team names as data attributes, and switch after the Bootstrap close event. Use text nodes and event listeners for provider fields. Keep sorted rosters, caching, headshot fallback, injury details and loading/error states. Test opening a second player while the first response is still pending.
- [x] **Simplify CSS after the markup stabilizes.** Share container widths and grid declarations in `Flask/static/styles.css:90–98,184–193,298–304,320–344,521–543`. Preserve individual gaps and padding. Compare desktop and narrow layouts across 980px and 720px, including modal scrolling. Check `app.js:1–22` against `styles.css:552–565` before changing reveal delays. CSS currently applies the delay only to elements with `data-delay`.

### 4. Simplify collection and dataset assembly

Paths in this section are under `src/Process-Data/` unless shown otherwise.

- [x] **Share date planning, keep source-specific writes.** `Get_Data.py:25–42,69–154` and `Get_Odds_Data.py:23–31,71–77,157–248` duplicate season selection and daily loops. Share inclusive date iteration and config parsing. Extract one daily fetch routine per source. Test new dates through today, gap backfills through yesterday, single-season filtering, empty responses, delays and three attempts for empty stats. Stats replace daily tables. Odds append to a season and replay stored dates to restore each team's last game.
- [x] **Build one complete training record per accepted matchup.** `Create_Games.py:77–182` rereads the same team table for multiple games and tracks seven lists. Cache the last date's frame without sorting the odds. Assemble each feature row and its labels together. Keep the 30-team guard, away `.1` suffixes, optional index columns, numeric conversions and label order. Repeat the full rebuild check. Of 17,224 candidate rows, 255 failed the 30-team guard.
- [x] **Reduce the team maps without changing identity.** `src/Utils/Dictionaries.py:36–233` has identical 2012, 2013 and 2014 maps. Derive them from one ordered list, keeping existing exports, season selection and fallback in `Create_Games.py:25–45,67–74`. Preserve Seattle, New Jersey, Charlotte and New Orleans history, both Clippers names and provider-specific abbreviations. Test a shuffled stats frame before replacing positional lookup. Exact raw-name equality would reject historical matches.
- [x] **Keep three explicit rest calculations.** Extract one lookup per team in `main.py:45–67` and `Add_Days_Rest.py:42–88`. The live path uses the latest schedule time at or before today, adds a day and defaults to 7. `Get_Odds_Data.py:127–154` uses an uncapped date difference and defaults to 7. Legacy tables start at 10 and use 9 for invalid, nonpositive or longer gaps. Test first games, back-to-backs, long breaks, both team roles and placeholders in the 2026 schedule.
- [x] **Keep historical date conversion explicit.** `Add_Days_Rest.py:33–39` and `src/Utils/tools.py:80–83` use a month cutoff with different invalid-input behavior. `Fix_Odds_Date_Format.py:14–29` advances the year after seeing January. They disagree on September/October 2020. Test both on the interrupted 2019–20 season before sharing parsing code. Preserve the repair commands and `--datasets` override.

## P3 · Simplify maintenance and onboarding

- [x] **Centralize paths, season settings and request parsing.** Resolve the schedule relative to the repository. Keep the current URL parameters for live and historical requests distinct (`main.py:19–21,85–86`, `config.toml:1–239`). Preserve the three different season lists and non-zero-padded dates. `Create_Games` currently uses section keys only. Split HTTP from JSON parsing in `src/Utils/tools.py:34–56` and test the existing empty/invalid response behavior before narrowing exception handling.
- [x] **Make modules importable from supported working directories.** Move shared implementations into packages with valid Python identifiers. Keep command wrappers in the hyphenated directories. Replace `importlib` setup in `Tests/test_get_data.py:11–14`, `test_get_odds_data.py:25–28` and `test_create_games.py:10–13` and scattered `sys.path` edits after root and subdirectory smoke tests pass. Preserve the alignment checker's CSV, explicit model and interactive live modes.
- [x] **Align setup instructions and dependencies.** Verify a clean Python 3.11 install, including direct imports of NumPy, Requests, joblib and Keras. Document the tested versions before changing pins. Update `README.md:53–74` with working dataset names and actual NN flags and filename patterns. Keep historical research notes separate from setup. Remove unused imports and consolidate duplicate helpers only after checking callers. Keep formatting changes in their own diff.

**Completion check for every cleanup change.** Run the original suite plus the relevant new fixtures. Compare data, model inputs and outputs against the same frozen inputs. Review command help, terminal output or rendered HTML for the entry points touched. Keep all shipped databases, models, schedules and user commands intact. Explain every intentional difference in a separate change.

**Reuse note for this workspace.** The separate integration branch at `2e400bac` already has thin training wrappers and shared prediction helpers in `src/Train-Models/train.py` and `src/Utils/legacy_predictions.py`. Review those patterns before writing new code. Copying them wholesale would change master’s behavior. For example, that trainer requires a `SnapshotDate` column missing from master's shipped table, and its prediction formatter changes the CLI text.

## Separate fixes that change behavior

These are existing issues on master. Prioritize the first two investigations before relying on model evaluations. Give each fix a regression test and describe which outputs change.

### Model inputs and evaluation

- [x] **Enforce pregame inputs in a versioned dataset.** `config.toml:1`, `Get_Data.py:56–61` and `Create_Games.py:138–145` join stats through the same date as the game. For 537 rows in the 2025–26 sample, both teams' games played increased by one versus the prior calendar day. In every one, the win increments matched the outcome. For Toronto–Milwaukee on October 24, 2025, the points averages even reconstruct 116 and 122, matching the recorded 238 total and −6 home margin. Validate a strictly earlier snapshot and fit NN/logistic imputation within training splits. Compare chronologically and retain the original table and models.
- [x] **Resolve the XGBoost totals order.** `Create_Games.py:167–174` and `XGBoost_Model_UO.py:19–46` put `OU` before the two rest columns. `XGBoost_Runner.py:145–153` puts it last. The NN trainer deliberately moves it last (`NN_Model_UO.py:36–49`). The shipped XGBoost JSON lacks feature names. Confirm its training order or produce a versioned replacement before switching. In `scripts/check_feature_alignment.py:24–57,119–169`, compare ordered columns with multiplicity, account for the 52 repeated live names versus stored away suffixes, and reject permutations even at the correct width.
- [x] **Verify calibration independently.** Both shipped calibration files reference `__main__.BoosterWrapper`, which the CLI lacks. `XGBoost_Runner.py:38–65` silently uses raw probabilities on any loading exception. Static inspection confirmed the references and a simulated lookup failure confirmed the fallback. Put new wrappers in a stable importable module, surface fallback status and test trusted old/new artifacts in separate processes. Compare probabilities and EV before enabling any restored calibration.
- [x] **Check the provenance of displayed metrics.** `Flask/templates/index.html:79–86` hard-codes ~69% and ~55%. Trace each to a model, dataset and evaluation period before presenting it as current.

### CLI and web results

- [x] **Keep home and away roles independent of the winner.** `XGBoost_Runner.py:68–82` prints the winner first. `Flask/app.py:23–51` assumes the first team is home. With Miami visiting Boston, choosing Miami reversed the board key and dropped both prices. Require the same away/home order and both prices for either pick. Preserve the CLI display order.
- [x] **Handle partial and manual inputs.** In both runners, string moneylines and missing prices raised `TypeError` even with `-kc` off (`NN_Runner.py:123–144`, `XGBoost_Runner.py:96–139`). Normalize manual prices at input, compute Kelly only when requested with valid values and distinguish unavailable prices from zero. Test missing totals and empty slates too. In `main.py:30–33,75,144–161` an unknown team can leave fewer rows than games, and no accepted rows raises a concatenation error.
- [x] **Represent a push explicitly.** `Create_Games.py:154–159` assigns class 2 to equal scores and lines. Both runners display it as OVER. For probabilities `[0.1, 0.1, 0.8]`, XGBoost displayed 80% and NN displayed 10%. Test UNDER, OVER and PUSH end to end, including the web display, before changing either renderer.
- [x] **Scope the modal listener.** `team_modal.html:82–88` attaches a roster handler to every modal, including the player profile where `.player-roster` is absent. Restrict it to roster elements and test opening, closing and reopening profiles without console errors.

### Storage and setup

- [x] **Reconcile the odds tables.** `Get_Odds_Data.py:207–209,244–248` appends to bare season names. `Create_Games.py:99–109` prefers `odds_<season>_new`, then `odds_<season>`, `<season>_new`, then `<season>`. The preferred 2023–24 table has 1,195 rows versus 1,255 in the bare table. Report both and reconcile per game before changing precedence. Test partial dates and missing-book rows, which currently advance rest state before a price lookup fails.
- [x] **Preflight repairs and defaults.** `Fix_Odds_Date_Format.py:35–63` can replace earlier tables before reaching the missing `odds_2023-24` source. Check all required tables and columns first and use a copy for repairs. The checker and both logistic trainers default to a missing table. Show available tables and document an explicit working selection before changing defaults. Verify the README's subdirectory command after fixing the `src` import in `Create_Games.py:9`.

## Reproduce the two model checks

Run from the root of an isolated export of the original master commit `61ab6c6d` with the project's Python 3.11 dependencies. This reads the shipped tables and raw XGBoost JSON. It does not use live data, calibration or training.

```python
import importlib
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import xgboost as xgb

with sqlite3.connect("file:Data/dataset.sqlite?mode=ro", uri=True) as db:
    games = pd.read_sql_query('SELECT * FROM "dataset_2012-26" ORDER BY rowid', db)

recent = games[games.Date >= "2025-10-21"]
advanced = matched = 0
with sqlite3.connect("file:Data/TeamData.sqlite?mode=ro", uri=True) as db:
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for day, rows in recent.groupby("Date"):
        prior = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        if prior not in tables:
            continue
        stats = db.execute(f'SELECT TEAM_NAME, GP, W FROM "{prior}"')
        previous = {team: (gp, wins) for team, gp, wins in stats}
        for game in rows.to_dict("records"):
            home, away = game["TEAM_NAME"], game["TEAM_NAME.1"]
            if home not in previous or away not in previous:
                continue
            (hg, hw), (ag, aw) = previous[home], previous[away]
            if (game["GP"] - hg, game["GP.1"] - ag) == (1, 1):
                advanced += 1
                result = game["Home-Team-Win"]
                matched += (game["W"] - hw, game["W.1"] - aw) == (result, 1 - result)
print(len(recent), advanced, matched)  # 540 537 537

trainer = importlib.import_module("src.Train-Models.XGBoost_Model_UO")
training, _ = trainer.prepare_data(games)
serving = training.copy()
serving[:, -3:] = training[:, [-2, -1, -3]]
model = xgb.Booster()
model.load_model(next(Path("Models/XGBoost_Models").glob("*_UO*.json")))
first = model.predict(xgb.DMatrix(training)).argmax(axis=1)
second = model.predict(xgb.DMatrix(serving)).argmax(axis=1)
print(len(first), (first != second).sum())  # 16969 5843
```
