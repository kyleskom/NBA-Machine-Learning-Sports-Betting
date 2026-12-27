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

# Preserve historical alphabetical indices, including the Clippers alias.
def _team_index(*, seattle=False, new_jersey=False, current=False):
    teams = set(team_codes.values())
    teams.remove("Oklahoma City Thunder" if seattle else "Seattle SuperSonics")
    teams.remove("Brooklyn Nets" if new_jersey else "New Jersey Nets")
    if current:
        teams.remove("Charlotte Bobcats")
        teams.add("Charlotte Hornets")
    index = {}
    for i, name in enumerate(sorted(teams)):
        index[name] = i
        if current and name == "Los Angeles Clippers":
            index["LA Clippers"] = i
    return index


team_index_07 = _team_index(seattle=True, new_jersey=True)
team_index_08 = _team_index(new_jersey=True)
team_index_12 = _team_index()
team_index_13 = team_index_12.copy()
team_index_14 = team_index_12.copy()
team_index_current = _team_index(current=True)
