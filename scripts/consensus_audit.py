"""Evaluate the odds-blind simulator on additional NBA finals without book payouts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast import availability, dynamic_availability, simulation
from src.forecast.train import metrics
from src.markets.consensus import STAGING, verified
from src.Players.archive import schedule
from src.Players.store import DB_PATH


def main():
    metadata = json.loads((STAGING / "verified-consensus.source.json").read_text())
    digest = metadata["sha256"]
    source = STAGING / (digest + ".csv")
    if sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed consensus archive")
    matches = verified(pd.read_csv(source))
    rows = matches.loc[~matches.archived_prices].rename(columns={"home_team": "Home", "away_team": "Away"})
    reports, audit, _, _ = availability.build_reports(rows, schedule(), DB_PATH, DB_PATH, evaluate=False)
    audit.to_csv(STAGING / "consensus-coverage.csv", index=False)
    print(audit.status.value_counts().to_string(), flush=True)
    if reports.empty:
        raise ValueError("No matched injury history for unpriced games")
    games = rows.loc[reports.index].copy()
    players = dynamic_availability.build_distributions(games)
    # Exclude even the closing total from the simulation. Only this independent
    # forecast and the later outcome audit see the games outside the price file.
    scores = simulation.build(games[["Date", "Home", "Away"]], players)
    results = games.join(scores)
    results.to_csv(STAGING / "consensus-audit.csv", index=False)
    won = results.home_score > results.away_score
    for name in ("sim_home", "open_home_win_prob", "close_home_win_prob"):
        print(name, metrics(won.astype(int), results[name]))
    print("No executable prices. No returns or closing-line value calculated.")


if __name__ == "__main__":
    main()
