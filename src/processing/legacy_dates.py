"""The two archive date conventions differ in the interrupted 2019–20 season."""

import re
from datetime import datetime


def parse_rest_date(date_string):
    """The original rest utility assigns September onward to the starting year."""
    year, month, day = re.search(r"(\d+)-\d+-(\d\d)(\d\d)", date_string).groups()
    year = year if int(month) > 8 else int(year) + 1
    return datetime.strptime(f"{year}-{month}-{day}", "%Y-%m-%d")


def parse_legacy_date(raw_date, base_year, seen_january):
    """The date migration follows the table's row order across New Year's Day."""
    parts = str(raw_date).split("-")
    if len(parts) < 3 or len(parts[2]) != 4:
        return None, seen_january
    month, day = parts[2][:2], parts[2][2:]
    seen_january = seen_january or month == "01"
    year = int(base_year) + int(seen_january)
    return datetime.strptime(f"{year}-{month}-{day}", "%Y-%m-%d").date(), seen_january
