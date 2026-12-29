team_codes = {
    'Atlanta': 'Atlanta Hawks',
    'NewJersey': 'New Jersey Nets',
    'Boston': 'Boston Celtics',
    'Brooklyn': 'Brooklyn Nets',
    'Charlotte': 'Charlotte Bobcats',
    'Chicago': 'Chicago Bulls',
    'Cleveland': 'Cleveland Cavaliers',
    'Dallas': 'Dallas Mavericks',
    'Denver': 'Denver Nuggets',
    'Detroit': 'Detroit Pistons',
    'GoldenState': 'Golden State Warriors',
    'Houston': 'Houston Rockets',
    'Indiana': 'Indiana Pacers',
    'LAClippers': 'Los Angeles Clippers',
    'LALakers': 'Los Angeles Lakers',
    'Memphis': 'Memphis Grizzlies',
    'Miami': 'Miami Heat',
    'Milwaukee': 'Milwaukee Bucks',
    'Minnesota': 'Minnesota Timberwolves',
    'NewOrleans': 'New Orleans Pelicans',
    'NewYork': 'New York Knicks',
    'OklahomaCity': 'Oklahoma City Thunder',
    'Seattle': 'Seattle SuperSonics',
    'Orlando': 'Orlando Magic',
    'Philadelphia': 'Philadelphia 76ers',
    'Phoenix': 'Phoenix Suns',
    'Portland': 'Portland Trail Blazers',
    'Sacramento': 'Sacramento Kings',
    'SanAntonio': 'San Antonio Spurs',
    'Toronto': 'Toronto Raptors',
    'Utah': 'Utah Jazz',
    'Washington': 'Washington Wizards',
}


def _team_index(*, seattle=False, new_jersey=False, current=False):
    """Reproduce the alphabetical row order of each historical stats feed."""
    names = set(team_codes.values())
    names.remove("Oklahoma City Thunder" if seattle else "Seattle SuperSonics")
    names.remove("Brooklyn Nets" if new_jersey else "New Jersey Nets")
    if current:
        names.remove("Charlotte Bobcats")
        names.add("Charlotte Hornets")

    positions = {}
    for position, name in enumerate(sorted(names)):
        positions[name] = position
        if current and name == "Los Angeles Clippers":
            positions["LA Clippers"] = position
    return positions


team_index_07 = _team_index(seattle=True, new_jersey=True)
team_index_08 = _team_index(new_jersey=True)
team_index_12 = _team_index()
team_index_13 = team_index_12.copy()
team_index_14 = team_index_12.copy()
team_index_current = _team_index(current=True)

_ALIASES = {
    "Los Angeles Clippers": "LA Clippers",
    "Charlotte Bobcats": "Charlotte Hornets",
    "New Orleans Hornets": "New Orleans Pelicans",
}


def canonical_team(name):
    """Normalize only for matching. Keep each provider's original display name."""
    return _ALIASES.get(name, name)


def team_positions(names):
    """Index a stats feed by identity, even when the rows have been shuffled."""
    positions = {}
    for position, raw_name in enumerate(names):
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Missing team name at position {position}")
        name = canonical_team(raw_name)
        if name in positions:
            raise ValueError(f"Ambiguous team name: {name!r}")
        positions[name] = position
    return positions
