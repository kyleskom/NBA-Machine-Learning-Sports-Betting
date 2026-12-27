# Collecting prices and player availability

Use Python 3.11 and `requirements-forecast.txt`. All commands run from the repository root. Collection is opt-in. The default CLI, Flask forecasts, model weights and first-observation paper ledger are unchanged. These tools use the built-in sportsbook and NBA adapters. They do not submit wagers.

## Run one observation

```bash
python -m src.forecast.capture
python -m src.forecast.capture --day 2026-12-26
```

The default day is today Eastern. A run captures the official injury report and daily lineups, calls the existing SBR scoreboard once for the slate, then joins the two sources by date and NBA team ID. It prints source outcomes, eligible moneyline books, lineup and injury coverage before tip, unresolved names, passes and any paper ticket changes. A partial slate, unavailable report or forecast error returns a nonzero exit code. Inspect the JSON before retrying. Valid observations are retained. An empty response on a scheduled date is unverified.

Both databases are local and ignored by Git. Use `--markets-db` and `--players-db` for independent runs. Keep their SQLite files together when backing up a study.

| File | Contents |
|---|---|
| `Data/market_observations.sqlite` | Scoreboard JSON and schedule, receipt and parser version, game revisions, both sides of each market, decision evidence and paper events |
| `Data/player_observations.sqlite` | NBA source artifacts, report versions, ingest results, validated player logs, finals and quarantined games |

## Automate collection and register the pilot

On macOS, install the local per-user LaunchAgent from the Python environment you use for forecasts.

```bash
python scripts/manage_capture.py install
python scripts/manage_capture.py status
python -m src.forecast.scheduler status
```

Installation registers the first 14 scheduled Eastern dates with every 30-minute cutoff still ahead, starts collection and reloads it at login. Reinstalling restarts the worker and preserves the original cohort. The current day's remaining games are collected even when earlier tips exclude it from the pilot. The background worker uses this checkout, its virtual environment and the two local databases. Keep the Mac awake, online and logged in. Switching branches, moving the project or removing its environment can interrupt collection. The job does not wake a sleeping Mac. A late wake cannot backdate observations.

- The scheduler reads the bundled UTC schedule, considers observed tip revisions, and batches games sharing a cutoff on the same slate. It starts collection 100 seconds before the 6-hour, 90-, 30-, 10- and 2-minute cutoffs. The 24-hour sample starts 160 seconds ahead to stagger tomorrow's requests. The five-minute freshness limit and actual receipt time determine eligibility. Never count a late result at an earlier cutoff.
- During the last 90 minutes it checks reports a minute after each quarter hour and requests another scoreboard if the returned player records change. There is no push feed. Paper signals trigger a price recheck after 35 seconds. The worker requests finals 4 and 10 hours after the last tip. It continues sampling future slates after the pilot closes, while games remain in the schedule.
- The market database stores the cohort in `capture_pilot` and job times and results in `capture_jobs`. A single-worker lock and completed job keys protect against duplicate polls. Interrupted work can resume until the deadline. Failed requests are logged. Review recent outcomes with the scheduler status command or inspect `~/Library/Logs/com.kyleskom.nba-capture.log`.
- The worker updates `Data/Backtests/capture-pilot.json` about every 15 minutes until the last pilot tip. Status computes a fresh view on demand. The report counts cutoffs due, receipts including failures, games observed, two-sided moneylines, three-book coverage and both teams' injury and lineup coverage. Earlier missed windows are labeled `before_start`. Unobserved games and dates remain in the denominator. The 30-minute score needs three simultaneous books on at least 80% of games. `target_met` stays null until all 14 slates have reached their last tip. The target measures coverage only.

Remove the LaunchAgent with `python scripts/manage_capture.py remove`. Saved data stays in place. For a foreground worker on macOS or Linux, run `python -m src.forecast.scheduler start` once to register the dates, then `python -m src.forecast.scheduler run`. Use `tick` for a single due batch with no waiting. Use only one worker per database. All three commands accept `--markets-db`, `--players-db` and `--report` to isolate a separate study.

## Replay and measure coverage

```bash
python -m src.forecast.capture --day 2026-12-25 --as-of 2026-12-25T20:15:00-05:00
python -m src.markets replay --day 2026-12-25 --as-of 2026-12-25T20:15:00-05:00
python -m src.markets movement --day 2026-12-25 --as-of 2026-12-25T20:30:00-05:00
python -m src.markets coverage --day 2026-12-25
python -m src.markets pilot --day 2026-12-25
```

These views use local receipts only. Replay takes an offset-aware ISO timestamp. It never re-fetches statistics or generates retroactive decisions. With no prior receipt the slate is empty. For a standalone odds observation use `python -m src.markets collect --day YYYY-MM-DD`. This records prices only. Use the combined command for paper rechecks.

- Each full-game pair requires matching sides, book and line, valid American prices and a pregame status. A later missing, failed, suspended or incomplete observation invalidates old prices. Tip revisions are retained. Cross-date links require the same ordered teams and an explicit match number or provider ID.
- The pinned scraper combines feeds internally and usually omits event IDs, price publication times and suspension indicators. We save its returned JSON. Receipt time is the fallback for price age. A repeated quote does not prove the book was accepting bets. The schedule is a local reference and may lag postponements.
- Window counts use the latest observation no later than each cutoff. The default maximum age is 300 seconds. The markets-only pilot command is a rolling diagnostic. Use scheduler status for the fixed prospective cohort. The diagnostic tests whether three distinct moneyline books were simultaneously available at 30 minutes for at least 80% of games across 14 completed scheduled slates. Unobserved dates count against coverage. Book names alone do not establish independent pricing.

### Inspect pregame line movement

`movement` compares the first valid recorded pair for each book and market with its latest eligible pair at the requested cutoff. The first observation may come after a sportsbook opened. Both prices must refer to the same game, tip time, market and book. The earlier pair must have been fresh when recorded. The latest pair must pass normal replay checks at the decision. A repeated provider timestamp cannot establish a second observation.

Each game lists the contributing books, receipt times and changes. The features are medians of within-book changes. A positive moneyline change means a higher no-vig home probability, with 0.02 representing two percentage points. Spread change uses the signed home handicap, so moving from −2.5 to −3.5 gives −1. Total change uses points. A book count of zero means no comparison was possible. A nonzero count and zero change mean the observed median was unchanged.

The December 25 sample has no usable pregame pairs. The `2026/major` odds archive lacks receipt times and its consensus file lacks individual sportsbook prices. Neither can establish movement at an earlier decision. Spread evaluation requires both prices and a signed line observed together. Any accompanying no-vig probability comes from that same book and receipt.

## Inspect the separate paper control

Only today's fresh moneylines can generate a signal. Each book gets the existing forecast using its own no-vig price. The highest estimated return across books and sides must reach 2%. This policy is a new comparison for research. The original single-book control remains available. This capture control stores player reports as evidence and keeps its original probabilities. The separate [optional CLI injury model](../README.md#optional-injury-forecast) can score covered games using the same local reports.

One signal per game under `same-book-ml-2pct-v1` is allowed. The scheduler rechecks automatically. In manual mode, **run the combined command again 30–120 seconds after a signal** to observe the simulated fill. A recheck must see the same book and side at equal or better payout before tip. An earlier eligible recheck cannot be skipped. A worse price, unavailable market, expired signal or schedule change voids the simulation when next checked. A filled ticket settles for one unit of risk on a matching final from a later capture. Missing finals leave tickets open. These timing and fill assumptions are experimental.

```sql
SELECT game_id, recorded_at, stage, detail FROM ticket_events ORDER BY recorded_at;
SELECT decided_at, game_id, json_extract(evidence, '$.paper_reason') AS reason
FROM decisions ORDER BY decided_at;
```

## Collect NBA evidence separately

```bash
python -m src.Players.reports --date 2026-12-25
python -m src.Players.ingest --season 2026-27
python -m src.Players.ingest --season 2025-26
python -m src.Players.ingest --season 2025-26 --season-type Playoffs
```

The player tools adapt the NBA paths from `2026/major`. Use a fresh database. The old LFS player archive and other providers are excluded. The game-log importer compares individual box scores against independent NBA team totals and final outcomes. Both teams must have 240 minutes plus 25 per overtime, allowing half a minute per participating player for rounding. Conflicting team assignments, invalid games and changes to earlier accepted results go to `player_game_quarantine` with evidence. An exit code of 1 can indicate partial success. Inspect the returned counts. Starter, position and DNP fields stay null if omitted. A zero-minute appearance is distinct from a missing row. The `history_before` function requires an earlier game date and receipt before the decision.

```bash
python -m src.Players.reports --date 2026-12-25 --report-at 2026-12-25T15:00:00-05:00
python -m src.Players.reports --date 2026-12-25 \
  --decision-at 2026-12-25T15:30:00-05:00 --tip-at 2026-12-25T16:00:00-05:00
```

The first command requests one official PDF slot, if available. The second reads observations with effective time, publication when known, and actual receipt no later than the decision. Decisions must precede the specified tip. This is a slate report. Use only the teams playing at that tip, or use the combined replay to select the teams automatically. Adding `--research` to the second command permits later retrieval of already published evidence. The live path never uses that mode. Without reliable publication time even research replay waits for receipt.

Official PDFs can omit IDs. A unique normalized name on the same team's observed roster can link a player. Unmatched names stay unresolved. Report gaps stay unknown. Daily lineups can contain only starters. A partial roster cannot establish the absence of another player. Roster intervals record observed affiliation changes. Trade dates, restrictions and two-way assignments are known only where supplied. Box scores never fill historical pregame availability.
