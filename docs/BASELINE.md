# Phase 1 · Preserve the NBA research baseline

**Keep real money at PASS.** The default model reproduces. Historical data quality and reuse rights still block promotion. The registered trial keeps all [110 games across 14 dates](closing-study/registration.json), including elapsed games. None of these commands fetch odds, call an API, place a bet, register a trial or replace a missed observation.

## Run before a refresh or a new experiment

Use Python 3.11 on macOS or Linux with [the forecast dependencies](../requirements-forecast.txt). Run from the repository root. Stop collectors and training jobs first.

```bash
python -m src.forecast.baseline check
python -m src.forecast.baseline snapshot phase-1
python -m src.forecast.baseline verify phase-1
```

- **Check** validates the [55-file lock](baselines/phase-1.json) from [the reviewed revision](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/tree/b6a9b1ba70cbfda276688452f9564c073b75549b), reconstructs the default forecast in memory and checks the evidence available on this machine. A successful exit means the evidence reproduced. Read `stored_data`, `missing_local`, `sources` and each replay status separately. CI runs this before training.
- **Snapshot** repeats the check and copies the evidence into a new, ignored `Data/Backtests/baselines/<name>/` directory. Allow about 1.4 GB with the reviewed local observations. Choose a new name for each run. Copies are checked before the manifest is published. Incomplete copies have no valid manifest and checksum pair. Keep the entire directory private.
- **Verify** checks the saved manifest checksum, file inventory and each file digest independently of the active databases. A checksum detects accidental changes. Keep a separate trusted copy of the manifest digest if you need to detect replacement of both files.
- For a historical replay, use a separate clean checkout at the manifest's `runtime.revision`. Verify the snapshot, then restore only the listed local files into that checkout. Keep the registered database and model directory together. Never copy old ledgers over current observations. A dirty or unknown revision needs separate source preservation.

The audit opens SQLite databases read-only, holds a shared transaction while reading the original bytes and refuses WAL databases or journal sidecars. If it refuses a database, stop writes and use a consistent offline copy. Never delete a sidecar to force a check. A missing optional database stays absent.

## What the manifest preserves

| Evidence | Public checkout | Additional private evidence when present |
|---|---|---|
| Default | Model, evaluation, team, odds and pregame databases | Forecast predictions and local run outputs |
| Research | Schedules, history, market archive, three studies' CSV and JSON results, registration | Closing, lineup and news study CSV and JSON outputs |
| Forward trial | Registration, expected model fingerprint and policy | Trial specification in `Data/market_observations.sqlite`, all 25 files in the registered forward directory, player observations and optional paper ledger |
| Reproduction | Dependency files, legacy models and their metadata | Runtime versions, source register, SHA-256 digests and replay results in `manifest.json` |

The report separates the original revision, current checkout and source fingerprint, fitted model parameters, ordered feature columns, training dates, input hashes and decision policy. The policy fingerprint covers the paper rules, thresholds and selection and grading functions. Existing ledger identifiers stay intact. Local trial verification binds the exact stored specification to the public trial ID and checks weights, rules, slate counts, archive hash and feature order. A clean clone reports the private bundle and ledgers as unavailable. An incomplete enrollment, orphaned registered weights or changed evidence fails the check.

## What reproduced

The [default model](../Models/forecast.json) trained on 17,852 moneyline games from November 2, 2012 through December 23, 2026. The [evaluation](../Models/evaluation.json) uses earlier-season fits and runs through December 25. The later games belong in the evaluation. The audit uses the saved cutoff for the final fit. It checks the full model and evaluation with numerical tolerance of 1e-9 and compares all 1,383 prediction rows when the local CSV exists.

The forward model used 5,518 rows from October 29, 2021 through December 25, 2026 and 43 inputs. The [closing study](closing-study/README.md) replay checked 62,972 saved decision rows across 100 cohort, model and period summaries. These include repeated games. The check regrades saved probabilities without refitting the tree or neural ensembles. In a public clone it still checks the archive, game overlap and tracked results by digest. It withholds arm comparisons when the decision ledger is missing.

### Like-for-like moneylines

We joined one row per date, home team and away team, checked both moneylines, sportsbook labels and winner, then required each arm to reproduce its raw picks and payouts under the default flat one-unit, 2% expected-return rule. We excluded capped and stressed payouts. These 1,149 games span 186 dates from October 31, 2025 through December 25, 2026.

| Model on the same games | Log loss ↓ | Paper bets | Gross units |
|---|---:|---:|---:|
| No-vig market | 0.570127 | — | — |
| Default | 0.570646 | 1 | −1.00 |
| XGBoost, Platt | 0.569831 | 29 | +19.50 |
| XGBoost, anchored | 0.570037 | 0 | 0.00 |
| Neural, Platt | 0.570058 | 51 | +4.30 |
| Neural, anchored | 0.570268 | 8 | +9.65 |

The default evaluation contains 234 additional games outside the closing sample. Requiring late-report coverage removes another 63, leaving 1,086 matched games in a separately fitted cohort. No matched winner or moneyline differs. Only 71 of 1,149 games identify a book in both archives, all FanDuel. The other 1,078 match on prices with both book labels missing. None prove a DraftKings NY fill. Prices lack trustworthy pregame observation times, and these seasons have already informed research choices. The small differences in log loss and sparse paper returns cannot establish an executable edge.

### Data repair queue

The research path [reconciles scores in memory](../src/forecast/study.py) against verified player-log finals. The default path retains the stored scores. Three common games disagree on total points while preserving the winner. Keep totals out of this comparison.

| Date | Away at home | Default points | Research points |
|---|---|---:|---:|
| 2026-02-22 | Orlando at LA Clippers | 222 | 220 |
| 2026-03-09 | Memphis at Brooklyn | 244 | 241 |
| 2026-03-16 | Phoenix at Boston | 234 | 232 |

The separate strict check fails on the reviewed data. It screens 102,355 game rows and 170 sampled team snapshot dates. Its 599 flags include repeated records across legacy tables. The 490 postgame feature flags occur in four legacy tables. None are assigned to `dataset_pregame`. There are also 68 suspect totals, 28 suspect scores, 7 invalid margins, 4 team identity flags and 2 source mismatches. Treat these as review flags and retain the originals. Generate row details privately with the command below. Exit code 1 indicates findings.

```bash
mkdir -p Data/Backtests
python scripts/check_data_quality.py --report Data/Backtests/quality-review.json
```

For Phase 2, reconcile finals and rest in a new dataset version, document exclusions by game key and rerun this same matched evaluation. Preserve the original replay and the prospective cohort.

## Free data only

The [source register](data-sources.json) covers feeds, artifacts and input groups, with evidence links and separate decisions for archiving, training, private paper use and raw redistribution. Reviewed December 27, 2026. Recheck the linked terms and free plan limits before activating a provider. The on-demand ESPN and Covers displays remain outside these four uses.

```bash
python -m src.forecast.permissions archive propline the_odds_api sharpapi
python -m src.forecast.permissions train the_odds_api
python -m src.forecast.permissions paper sharpapi
```

Use `permissions.require_free(permissions.load(), source_ids, purpose)` before adding a new input. Include every upstream source and check each intended use. Unknown, restricted or unverified inputs and unsupported purposes fail closed. For example, adding `nba_stats` to the training command returns an error. This is a source-level review for new research. It does not enforce endpoint quotas or retrofit the existing collectors.

The current candidates are [PropLine odds](https://prop-line.com/terms), [The Odds API current odds](https://the-odds-api.com/terms-and-conditions.html) and [SharpAPI delayed odds](https://sharpapi.io/terms). The register describes free tiers only. Exclude paid books and history. Record the actual receipt time, enforce quotas and stop at the free limit. Check DraftKings and FanDuel coverage in New York before relying on a national line. Label delayed observations explicitly.

These permissions cover the identified odds uses. Separate rights are needed for other inputs, especially [NBA statistics under section 9](https://www.nba.com/termsofuse). A public file, an open-source scraper or manual entry alone cannot establish those rights. Keep the existing bundles as offline controls. No raw redistribution or real-money use is approved by this review.
