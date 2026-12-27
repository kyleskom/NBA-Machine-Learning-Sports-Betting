"""Local chronological moneyline experiments. Nothing here places wagers or promotes models."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from src.Utils.Data_Validation import canonical_team, read_table, selected_odds_tables, table_names
from src.Players.identity import team_id
from . import ODDS
from .candidates import extend
from .features import build, MONEY
from .model import refit_variant
from .rotation import build_rotation
from .situations import build_situations
from .train import KEY, historical, split

DEV = (2021, 2022, 2023, 2024)
TEST = (2025, 2026)
EARLY = tuple(range(2016, 2021))
END = "2026-12-26"  # exclusive cutoff for the frozen research sample
COST = .01  # stress haircut on winning profit, not on stake
BASE = "Team + market"


def signed_line(rows):
    """Recover the spread magnitude. Legacy prices only identify the likely favorite."""
    raw = pd.to_numeric(rows.Spread, errors="coerce")
    fair = rows.fair.astype(float)
    signed = rows.Date >= "2022-10-01"
    points = raw.where(signed, raw.abs() * np.sign(fair - .5))
    # Reject grossly inconsistent pairs without consulting outcomes.
    equivalent = 12 * ndtri(fair)
    valid = (raw.abs() <= 30) & (raw * 2 % 1 == 0) & ((points - equivalent).abs() < 5)
    valid &= signed | ((fair != .5) & (raw != 0))
    return points.where(valid)


def design(rows, path):
    x = extend(rows, build(rows))
    rot, player = build_rotation(rows, path)
    situ, schedule = build_situations(rows, path)
    if not rot.rot_covered.any():
        raise ValueError("No usable player history. Run scripts/backfill_player_logs.py first.")
    x = pd.concat([x, rot, situ], axis=1)
    spread = signed_line(rows)
    x["spread_gap"] = (spread - 12 * ndtri(rows.fair)).fillna(0.)
    x["spread_total"] = (spread * (rows.OU - 220) / 100).fillna(0.)
    x["projected_margin"] = ndtri(rows.fair) * 12
    x["pace_risk"] = x.market * (x.pace - 200)
    x["shooting_risk"] = x.market * (x.shot_mix - .75)
    x["late_season"] = x.late * x.market
    groups = {
        "Market calibration": ["market", "market_tail"],
        "Book margin": ["vig", "price_slope", "home_dog"],
        "Spread vs price": ["spread_gap", "spread_total"],
        "Scoring variance": ["pace_risk", "shooting_risk", "late_season"],
        "Team performance": MONEY[2:],
        "Recent vs expectation": ["last_net", "surprise", "elo"],
        **schedule, **player,
    }
    if x.columns.duplicated().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid research matrix")
    return x, groups


def reconcile(rows, path):
    """Use verified scores as labels and in subsequent histories only. Never overwrite sources."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        finals = pd.read_sql_query("""
            SELECT GAME_DATE AS Date, TEAM_ID, OPPONENT_TEAM_ID, HOME_AWAY, SUM(PTS) AS points
            FROM player_game_logs JOIN player_game_finals USING(game_id)
            WHERE SOURCE='nba' AND GAME_DATE<=? GROUP BY game_id, TEAM_ID
        """, con, params=[rows.Date.max()])
    official = finals.pivot(index=["Date", "TEAM_ID", "OPPONENT_TEAM_ID"],
                            columns="HOME_AWAY", values="points")
    key = pd.MultiIndex.from_arrays([rows.Date, rows.Home.map(team_id), rows.Away.map(team_id)])
    home = official.HOME.reindex(key).to_numpy()
    away = official.AWAY.reindex(key.swaplevel(1, 2)).to_numpy()
    valid = np.isfinite(home + away)
    if (valid & ((home > away) != rows["Home-Team-Win"])).any():
        raise ValueError("Winner conflicts with official final. Review the game before scoring.")
    changed = valid & ((home + away != rows.Score) | (home - away != rows.Win_Margin))
    rows = rows.copy()
    audit = rows.loc[changed, KEY + ["Score", "Win_Margin"]].copy()
    audit["official_home"], audit["official_away"] = home[changed], away[changed]
    rows.loc[valid, "Score"] = home[valid] + away[valid]
    rows.loc[valid, "Win_Margin"] = home[valid] - away[valid]
    return rows, audit, finals


def rebuild_rest(rows, schedule, finals):
    """Calendar days since the team's last game, across venues and missing quotes."""
    played = pd.concat([finals[["Date", "TEAM_ID"]], *[
        pd.DataFrame({"Date": frame.Date, "TEAM_ID": frame[side].map(team_id)})
        for frame in (schedule, rows) for side in ("Home", "Away")
    ]], ignore_index=True).drop_duplicates().sort_values("Date")
    played["gap"] = pd.to_datetime(played.Date).groupby(played.TEAM_ID).diff().dt.days
    intervals = played.set_index(["Date", "TEAM_ID"]).gap.fillna(7).clip(upper=7)
    result = rows.copy()
    for side in ("Home", "Away"):
        keys = pd.MultiIndex.from_arrays([rows.Date, rows[side].map(team_id)])
        column = "Days-Rest-" + side
        result["archived_" + side] = rows[column]
        result[column] = intervals.reindex(keys).to_numpy(int)
    return result


def data(path, end, *, repair_rest=True):
    rows, _ = historical()
    rows = rows[rows.Date < end].copy()
    if rows.empty or not (rows.SnapshotDate < rows.Date).all():
        raise ValueError("Expected team snapshots strictly before each game")
    with closing(sqlite3.connect(ODDS.as_uri() + "?mode=ro", uri=True)) as con:
        lines = pd.concat([read_table(con, name)[KEY + ["Spread", "Points"]]
                           for name in selected_odds_tables(table_names(con))])
    for key in ("Home", "Away"):
        lines[key] = lines[key].map(canonical_team)
    rows = rows.merge(lines.loc[lines.Date.isin(rows.Date), KEY + ["Spread"]], on=KEY, how="left", validate="one_to_one")
    rows, audit, finals = reconcile(rows, path)
    if repair_rest:
        played = lines[(lines.Date < end) & (pd.to_numeric(lines.Points, errors="coerce") > 0)]
        rows = rebuild_rest(rows, played, finals)
    return rows, *design(rows, path), audit


def model_sets(groups):
    rotation = [name for name in groups if name.startswith(("Rotation", "Player", "Role"))]
    schedule = ["Schedule density", "Travel", "Adjusted margin", "Matchup"]
    def cols(names):
        return [column for name in names for column in groups[name]]
    return {
        BASE: MONEY,
        "Price": cols(["Market calibration", "Book margin", "Spread vs price", "Scoring variance"]),
        "Player": MONEY + cols(rotation),
        "Situation": MONEY + cols(schedule),
        "Context": ["market", "market_tail"] + cols(schedule + rotation),
        "Combined": cols(groups),
    }


def margin(train, y, held, columns, penalty):
    """Fit a shrinkage correction to market-implied point margin, then translate back."""
    a = train[columns].to_numpy()
    scale = a.std(0)
    scale[scale < 1e-8] = 1
    mean = a.mean(0)
    def matrix(frame):
        return np.column_stack([np.ones(len(frame)), (frame[columns].to_numpy() - mean) / scale])
    design = matrix(train)
    target = np.clip(np.asarray(y) - train.projected_margin.to_numpy(), -30, 30)
    coef = np.linalg.solve(design.T @ design + penalty * np.eye(design.shape[1]), design.T @ target)
    return ndtr((held.projected_margin.to_numpy() + matrix(held) @ coef) / 12)


def boosted(train, y, held, columns):
    """Small fixed-depth trees on top of market logits. No test-driven early stopping."""
    import xgboost as xgb
    def inputs(frame, labels=None):
        return xgb.DMatrix(frame[columns].to_numpy(), label=labels, base_margin=frame.market.to_numpy(), nthread=1)
    model = xgb.train(dict(objective="binary:logistic", max_depth=2, eta=.04, min_child_weight=80,
                           reg_lambda=100, nthread=1, seed=42), inputs(train, np.asarray(y)), num_boost_round=45)
    return model.predict(inputs(held))


def compact_columns(groups):
    exclude = groups["Rotation continuity"] + groups["Book margin"]
    return [c for c in model_sets(groups)["Combined"] if c not in exclude]


def folds(rows, x, groups, years, ablations=False):
    sets = model_sets(groups)
    out = []
    for year in years:
        past, test = split(rows, year)
        if not test.any() or not past.any():
            raise ValueError(f"Missing fold {year}")
        a, b = x[past], x[test]
        y = rows.loc[past, "Home-Team-Win"].astype(int)
        def fit(cols, penalty):
            return refit_variant(a, y, b, "moneyline", penalty, cols)
        values = {"No vig": rows.loc[test, "fair"].to_numpy(), "Control": fit(MONEY, 5000)}
        for name, cols in sets.items():
            for penalty in (500, 5000):
                if name == BASE and penalty == 5000:
                    continue
                values[f"{name} / {penalty}"] = fit(cols, penalty)
            values[f"{name} / margin"] = margin(a, rows.Win_Margin[past], b, cols, 5000)
        # Second pass. Compare a simpler rotation, a blend and a nonlinear correction.
        compact = compact_columns(groups)
        values["Compact"] = fit(compact, 500)
        values["Boosted"] = boosted(a, y, b, sets["Combined"])
        values["Blend"] = np.mean([values[n] for n in ("Situation / 500", "Combined / 500", "Compact")], axis=0)
        if ablations and year in DEV + TEST:
            for label, cols in groups.items():
                values["Without " + label] = fit([c for c in sets["Combined"] if c not in cols], 500)
            for col in compact:
                values["Drop " + col] = fit([c for c in compact if c != col], 500)
        out.append(pd.DataFrame(values, index=b.index))
    return pd.concat(out)


def odds(rows):
    prices = rows[["ML_Home", "ML_Away"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (np.abs(prices) < 100).any():
        raise ValueError("Invalid American odds")
    return np.where(prices > 0, prices / 100, -100 / prices)


def policy(rows, prob, threshold=.02, cap=np.inf):
    """Flat risk. Rank once by EV at posted prices, then stress actual payout separately."""
    if isinstance(prob, pd.Series) and not rows.index.equals(prob.index):
        raise ValueError("Misaligned probabilities")
    p = np.asarray(prob)
    if p.shape != (len(rows),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    net = odds(rows)
    ev = (1 + net) * np.column_stack([p, 1 - p]) - 1
    side = ev.argmax(axis=1)
    idx = np.arange(len(rows)), side
    win = rows["Home-Team-Win"].to_numpy() == (1 - side)
    bet = (ev[idx] >= threshold) & (net[idx] <= cap)
    units = np.where(bet, np.where(win, net[idx], -1.), 0.)
    after = units - COST * np.maximum(units, 0)
    return pd.DataFrame(dict(probability=p, ev=ev[idx], pick=np.where(bet, np.where(side, "away", "home"), "pass"),
                             units=units, stressed=after), index=rows.index)


def summary(rows, ledger, draws=0):
    gains = ledger.stressed.to_numpy()
    n = int(np.count_nonzero(gains))
    path = np.cumsum(np.r_[0., gains])
    sums = dict(games=len(rows), bets=n, wins=int((gains > 0).sum()), gross=ledger.units.sum(),
                units=gains.sum(), roi=gains.sum() / n if n else None,
                without_best=gains.sum() - max(0, gains.max()),
                drawdown=(np.maximum.accumulate(path) - path).max())
    if draws and n:
        daily = pd.DataFrame(dict(units=gains, bets=(gains != 0))).groupby(rows.Date.to_numpy()).sum()
        active = daily[daily.bets > 0].to_numpy()
        if len(active) >= 10:
            indices = np.random.default_rng(42).integers(len(active), size=(draws, len(active)))
            totals = active[indices].sum(axis=1)
            sums["low"], sums["high"] = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
    return sums


def stress_test(ledger):
    """Vary payout costs on fixed picks. Include adverse periods without re-selecting."""
    seasons = years_for(ledger)
    results = []
    for period, years in [("all", EARLY + DEV + TEST), ("later", TEST)]:
        sample = ledger[seasons.isin(years)]
        for cost in (0., COST, .03, .05, .10):
            gains = sample.units - cost * sample.units.clip(lower=0)
            yearly = gains.groupby(years_for(sample)).sum()
            stats = summary(sample, sample.assign(stressed=gains), draws=5000 if cost == COST else 0)
            results.append(dict(period=period, haircut=cost, excluding_best_year=gains.sum() - yearly.max(),
                                positive_periods=int((yearly > 0).sum()), **stats))
    return pd.DataFrame(results)


def years_for(rows):
    days = pd.to_datetime(rows.Date)
    return days.dt.year - (days.dt.month < 10).astype(int)


def adaptive(rows, forecasts):
    """Choose using only prior out-of-fold returns. Never include diagnostic removals."""
    years = years_for(rows)
    candidates = ["Situation / 500", "Combined / 500", "Compact", "Blend",
                  "Player / 500", "Context / 500", "Boosted"]
    histories = {}
    for name in candidates:
        ledger = policy(rows, forecasts[name], .02, 4)
        histories[name] = ledger.stressed.groupby(years).sum()
    returns = pd.DataFrame(histories)
    selected, decisions = [], []
    for year in sorted(years.unique()):
        past = returns[returns.index < year].tail(4)
        if len(past) < 3:
            continue
        # Exclude each candidate's best year and penalize its worst draw.
        score = past.sum() - past.max() + past.min().clip(upper=0)
        choice = score.idxmax() if score.max() > 0 else "No vig"
        selected.append(forecasts.loc[years == year, choice])
        decisions.append(dict(year=int(year), trained_through=int(past.index.max()), choice=choice,
                              score=float(score.max())))
    return pd.concat(selected), pd.DataFrame(decisions)
