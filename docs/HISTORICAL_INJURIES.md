# Historical NBA injury reports

The official NBA publication time and local receipt time answer different questions. Historical replay can use the later of the printed report time and the PDF creation timestamp. Live forecasts also require receipt before the decision. The collector preserves the PDF, URL, content digest and both timestamps. Re-running skips previously imported slots. An unavailable, late or unrecognized report leaves a gap.

## Standard afternoon sample

Run from the repository root after preparing NBA player logs and schedules. The optional player-date flag includes dates with verified NBA finals even when a local tip is missing. A verified tip is still required for replay.

```bash
mkdir -p Data/Backtests
python scripts/backfill_injury_reports.py --db Data/player_observations.sqlite \
    --include-player-dates --start 2021-10-01 --end 2026-12-25 \
    > Data/Backtests/injury-afternoon.jsonl
```

The primary study looks for the 4:30 p.m. Eastern report and requires publication by 4:45. The backfill exits nonzero if any date failed. Inspect the JSON lines for missing or invalid dates. Saved observations remain available after a partial run.

## Independent early afternoon sample

The [early report feature archive](../Data/history/injuries-1345.csv.gz) covers 2,332 eligible games. The local import recovered 472 reports containing 22,913 status entries between December 18, 2018 and July 20, 2021. Each game includes the publication time, decision time, scheduled tip and PDF digest. Some older seasons have a 1:30 p.m. report. Collect those separately. The old nine-column layout lists both current and previous status. The adapter keeps the current designation and separates injury reasons from player names.

```bash
mkdir -p Data/Backtests
python scripts/backfill_injury_reports.py --report-hour 13 \
    --db Data/Backtests/deep-dive/reports-1330.sqlite \
    --start 2018-10-01 --end 2021-09-30 \
    > Data/Backtests/injury-early.jsonl
```

This independent replay uses a 1:45 p.m. Eastern decision and at least 30 minutes to tip. It reads the existing player history and emits an audit plus pregame game features. The default 4:45 p.m. training sample excludes these observations.

```bash
python - <<'PY'
from pathlib import Path
from src.Players.archive import schedule
from src.Players.store import DB_PATH
from src.forecast.availability import build_reports

out = Path("Data/Backtests/deep-dive")
tips = schedule()
games = tips[tips.Date.between("2018-10-01", "2021-09-30")]
games = games[~games[["Home", "Away"]].eq("To be announced").any(axis=1)]
features, audit, _, _ = build_reports(
    games, tips, DB_PATH, out / "reports-1330.sqlite", report_hour=13, evaluate=False)
games.loc[features.index, ["Date", "Home", "Away"]].join(features).to_csv(
    out / "features-1345.csv", index=False)
audit.to_csv(out / "coverage-1345.csv", index=False)
print(audit.status.value_counts())
PY
```

Use the audit to check roster matches and missing reports. A player who never appeared in the recent rotation can be absent from the projections. Earlier reports cannot establish an executable sportsbook price at that time.
