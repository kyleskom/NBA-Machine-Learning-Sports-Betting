"""Account for each frozen source finding without repairing or suppressing the v1 audit."""
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Utils.Data_Validation import audit_databases, canonical_team, read_table, validate_games
from .baseline import fingerprint
from .features import market_probability
from .train import KEY


# All 599 original findings, including their source, row or game, and detail.
FINDINGS_SHA256 = "803d849a86c58d0fc0c18eafb23453f9121722b68a226e08541ea5755d9d7155"
CORRECTED = {"Score", "Points", "Win_Margin", "Home-Team-Win", "OU-Cover",
             "Days-Rest-Home", "Days-Rest-Away"}


def _validate(original, candidate):
    if candidate.empty or not candidate.columns.is_unique:
        raise ValueError("Expected a nonempty candidate with distinct columns")
    evidence = {"FinalID", "HomePoints", "AwayPoints", "HomePrevious", "AwayPrevious", "snapshot_status"}
    missing = (set(original) | evidence) - set(candidate)
    if missing:
        raise ValueError(f"Missing candidate columns {sorted(missing)}")
    if candidate[list(evidence | CORRECTED)].isna().any().any():
        raise ValueError("Missing candidate evidence or labels")
    source = original.set_index(KEY, verify_integrity=True)
    selected = candidate.set_index(KEY, verify_integrity=True)
    if not selected.index.isin(source.index).all():
        raise ValueError("Candidate contains unrecognized game keys")
    fixed = source.columns.difference(CORRECTED)
    try:
        pd.testing.assert_frame_equal(source.loc[selected.index, fixed], selected[fixed],
                                      check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("Candidate changed frozen prices, snapshots or other protected inputs") from error

    # Pass the training fields to the original validator, excluding quote metadata and diagnostics.
    fields = original.columns.difference(["Sportsbook", "OverOdds", "UnderOdds"])
    dataset = candidate[fields].rename(columns={"Home": "TEAM_NAME", "Away": "TEAM_NAME.1"})
    # Two original June 2022 quotes have trailing nonbreaking spaces. Preserve raw values above.
    dataset = dataset.astype({"ML_Home": float, "ML_Away": float})
    odds = candidate.rename(columns={f"Days-Rest-{s}": f"Days_Rest_{s}" for s in ("Home", "Away")})
    issues = validate_games(dataset, "candidate", dataset=True) + validate_games(odds, "candidate")
    if issues:
        raise ValueError(f"Candidate failed the original validators with {len(issues)} findings. {issues[0]}")

    if (candidate.FinalID.duplicated().any() or not candidate.FinalID.map(
            lambda value: isinstance(value, str) and bool(value.strip())).all()):
        raise ValueError("Missing or duplicate final identity")
    sides = candidate.melt(id_vars="Date", value_vars=["Home", "Away"])
    if sides.assign(team=sides.value.map(team_id)).duplicated(["Date", "team"]).any():
        raise ValueError("A team appears twice on one slate")
    home, away = candidate.HomePoints, candidate.AwayPoints
    if not (home.add(away).eq(candidate.Score) & candidate.Score.eq(candidate.Points)
            & home.sub(away).eq(candidate.Win_Margin) & home.gt(away).eq(candidate["Home-Team-Win"])).all():
        raise ValueError("Final points, margin or winner disagree")
    fair = [market_probability(h, a) for h, a in zip(candidate.ML_Home, candidate.ML_Away)]
    if not np.allclose(fair, candidate.fair, rtol=0, atol=1e-12) or not candidate.OU.eq(candidate.OU_source).all():
        raise ValueError("Inconsistent prices or total line")
    if not candidate.snapshot_status.eq("verified").all():
        raise ValueError("Unverified candidate team snapshot")
    for side in ("Home", "Away"):
        prior = pd.to_datetime(candidate[side + "Previous"], format="%Y-%m-%d", errors="coerce")
        days = (pd.to_datetime(candidate.Date) - prior).dt.days
        if not (days.gt(0) & candidate["Days-Rest-" + side].eq(days.clip(upper=7))).all():
            raise ValueError(f"Invalid {side} previous game or rest interval")


def _check_calendar(candidate, calendar):
    gaps = defaultdict(list)
    for gap in calendar.gaps:
        for team in gap.teams:
            gaps[team].append(gap.day)
    fields = KEY + ["FinalID", "HomePoints", "AwayPoints", "HomePrevious", "AwayPrevious"]
    for row in candidate[fields].itertuples(index=False):
        final = calendar.final(row.Home, row.Away, row.Date)
        if final is None or (final.game_id, final.home_points, final.away_points) != (
                row.FinalID, row.HomePoints, row.AwayPoints):
            raise ValueError(f"Calendar final mismatch for {row.FinalID}")
        for team, day in ((final.home, row.HomePrevious), (final.away, row.AwayPrevious)):
            prior = calendar.previous(team, row.Date)
            if prior is None or prior.day != day or any(day < d < row.Date for d in gaps[team]):
                raise ValueError(f"Unknown or inconsistent previous game for {row.FinalID}")


def _key(issue):
    return issue["date"], canonical_team(issue["home"]), canonical_team(issue["away"])


def _snapshots(root, issues, candidate):
    """Independently verify both retained teams for every flagged snapshot or postgame join."""
    partial = {r["source"].split("/")[1] for r in issues if r["code"] == "team_identity"}
    keys = {_key(r) for r in issues if r["code"] == "postgame_features"}
    reviewed = candidate[candidate.index.isin(keys) | candidate.SnapshotDate.isin(partial)]
    evidence = {}
    with closing(sqlite3.connect((root / "Data/TeamData.sqlite").as_uri() + "?mode=ro", uri=True)) as con:
        for day in sorted(partial | set(reviewed.SnapshotDate)):
            snapshot = read_table(con, day)
            teams = snapshot.TEAM_NAME.map(team_id)
            if teams.duplicated().any() or not teams.eq(snapshot.TEAM_ID).all():
                raise ValueError(f"Ambiguous team identity on {day}")
            games = reviewed[reviewed.SnapshotDate.eq(day)]
            stats = snapshot.set_index("TEAM_ID").drop(columns=["TEAM_NAME", "Date", "index"], errors="ignore")
            for side, suffix in (("Home", ""), ("Away", ".1")):
                expected = stats.reindex(games[side].map(team_id))
                actual = games[[name + suffix for name in stats]]
                if not np.allclose(expected.to_numpy(float), actual.to_numpy(float), rtol=0, atol=1e-8):
                    raise ValueError(f"Unmatched or altered {side} team snapshot on {day}")
            evidence[day] = dict(teams=len(snapshot), games_checked=len(games))
    return evidence


def _disposition(issue, candidate, snapshots):
    if issue["code"] == "team_identity":
        evidence = snapshots[issue["source"].split("/")[1]]
        if evidence["games_checked"]:
            return dict(action="resolved", reason="Partial snapshot. Both teams and inputs verified.", **evidence)
        return dict(action="excluded", reason="No candidate uses this snapshot.", **evidence)
    key = _key(issue)
    if issue["source"].startswith("OddsData/") or issue["code"] == "suspect_total":
        if key in candidate.index:
            raise ValueError(f"Quarantined source game entered the candidate {key}")
        return dict(action="quarantined", reason="Unverified source price or result. No imputation.")
    if key not in candidate.index:
        return dict(action="excluded", reason="Legacy dataset omitted. No eligible candidate for this key.")
    row = candidate.loc[key]
    if issue["code"] == "postgame_features":
        return dict(action="resolved", reason="Rechecked against prior team snapshot.", snapshot=row.SnapshotDate)
    if issue["code"] in ("source_mismatch", "suspect_score"):
        return dict(action="resolved", reason="Replaced legacy score with verified final.",
                    final_id=row.FinalID, score=int(row.Score))
    raise ValueError(f"Unreviewed source finding {issue}")


def quality_gate(root: Path, original: pd.DataFrame, candidate: pd.DataFrame, *, calendar, audit=None) -> dict:
    """Return per-finding evidence for the candidate only. The original audit still fails."""
    root = root.resolve()
    audit = audit_databases(root / "Data") if audit is None else audit
    issues = audit["issues"]
    counts = Counter(r["code"] for r in issues)
    if fingerprint(issues) != FINDINGS_SHA256 or counts != audit["issue_counts"]:
        raise ValueError("Legacy audit changed. Review all findings before accepting a new baseline.")
    _validate(original, candidate)
    _check_calendar(candidate, calendar)
    selected = candidate.set_index(KEY, drop=False)
    snapshots = _snapshots(root, issues, selected)
    dispositions = [dict(issue, **_disposition(issue, selected, snapshots)) for issue in issues]
    return dict(status="passed", legacy_status="failed", original_games=len(original),
                candidate_games=len(candidate), excluded_games=len(original) - len(candidate),
                legacy_issue_counts=dict(counts), disposition_counts=dict(Counter(d["action"] for d in dispositions)),
                snapshots=snapshots, dispositions=dispositions)
