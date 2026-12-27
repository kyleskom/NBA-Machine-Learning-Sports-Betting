"""NBA injury-PDF and daily-lineup adapters ported from 2026/major."""
from datetime import date, datetime, timedelta, timezone
import io
import re
from zoneinfo import ZoneInfo

from .http import FeedError, get_bytes, get_json_with_metadata
from .identity import TEAM_NAMES, team_id

EASTERN = ZoneInfo("America/New_York")
PDF_PARSER_VERSION = "nba_official_pdf_v6"
PDF_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{:%Y-%m-%d_%I_%M%p}.pdf"
LINEUP_URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{:%Y%m%d}.json"
HEADERS = {"User-Agent": "Mozilla/5.0"}
# pypdf layout mode sometimes joins words ("Oklahoma CityThunder").
TEAM_LABELS = [(tid, re.compile(r"\s*".join(label.split()) + r"\b"))
               for tid, label in [*TEAM_NAMES.items(), (team_id("LAC"), "Los Angeles Clippers")]]
PLAYER = re.compile(r"(?P<last>.+),\s*(?P<first>[^,]+?)\s+"
                    r"(?P<status>Out|Doubtful|Questionable|Probable|Available)\b", re.I)
REPORT_TIME = re.compile(r"Injury\s*Report:\s*(\d+/\d+/\d{2}\s+\d+:\d+\s*[AP]M)")
LIMIT = re.compile(r"\b(\d{1,2})[- ]minutes?\s+(?:limit|restriction|cap)\b", re.I)
SECOND_INJURY = re.compile(
    r"(?:Strain|Sprain|Management),\s*(?:Left|Right)\s*(?:Ankle|Knee)\s+(?:Strain|Sprain)"
    r"|(?:Bone )?Bruise, (?:Left\s*)?Heel Contusion|Soreness, R Foot Inflammation"
    r"|(?:Tightness|Contusion|Tear), Injury Management|Contusion; Right knee, MCL Sprain"
    r"|Management, Right Hip Soreness|\(Nasal Fracture, Face Mask\)", re.I)


def utc_now():
    return datetime.now(timezone.utc)


def _parse_official_injury_text(text, game_date):
    """Only parse the target slate. Unknown columns must never inherit the prior team."""
    target = date.fromisoformat(game_date)
    day = team = None
    complete, records = set(), []
    reason_prefix = ""
    lines = text.splitlines()
    for i, raw in enumerate(lines):
        line = " ".join(raw.split())
        if not line or line.startswith(("Injury Report:", "Page ", "Game Date")):
            continue
        if match := re.match(r"\d{2}/\d{2}/\d{4}", line):
            day = datetime.strptime(match[0], "%m/%d/%Y").date()
            team = None
        if day != target:
            continue
        if line.startswith(("Injury/Illness", "G League", "Personal", "Return to")):
            reason_prefix = line
            continue
        if re.search(r"[A-Z]{2,3}@[A-Z]{2,3}", line):
            team = None
        for tid, pattern in TEAM_LABELS:
            if match := pattern.search(line):
                team = tid
                line = line[match.end():].strip()
                break
        if team is None:
            raise ValueError("Unrecognized team in NBA injury report")
        if "NOTYETSUBMITTED" in line.upper().replace(" ", ""):
            team = None
            reason_prefix = ""
            continue
        player = PLAYER.match(line)
        if not player:
            # Wrapped reasons straddle the player line in the official PDF.
            if "," in line:
                # Only accept known diagnosis phrases in an aligned Reason
                # column. Oct 2025 also wrapped one across a page boundary.
                prefix = lines[i - 2] if i >= 2 else ""
                column = len(raw) - len(raw.lstrip())
                same_page = (prefix.lstrip().startswith("Injury/Illness") and records
                             and records[-1]["reason"] == " ".join(prefix.split())
                             and len(prefix) - len(prefix.lstrip()) == column
                             and 0 < len(lines[i - 1].rstrip()) < column and PLAYER.search(lines[i - 1]))
                page_break = (i >= 3 and prefix.lstrip().startswith("Page ")
                              and REPORT_TIME.search(lines[i - 1]) and records
                              and records[-1]["reason"].startswith("Injury/Illness")
                              and PLAYER.search(lines[i - 3]) and i + 1 < len(lines))
                # December 2023 splits this diagnosis over three lines and two pages.
                wrapped = (page_break and records[-1]["reason"].endswith("Knee, Heel; Left")
                           and line == "Knee Bone Bruise, Left Heel"
                           and lines[i + 1].rstrip() == " " * column + "Contusion")
                continuation = (page_break and records[-1]["reason"].endswith(";")
                                and lines[i + 1].startswith(" " * column + "Injury/Illness"))
                if not (records and records[-1]["team_id"] == team and
                        (wrapped or SECOND_INJURY.fullmatch(line) and (same_page or continuation))):
                    raise ValueError("Unrecognized NBA injury row")
            if line and records and records[-1]["team_id"] == team:
                records[-1]["reason"] = (records[-1]["reason"] + " " + line).strip()
            continue
        complete.add(team)
        reason = (reason_prefix + " " + line[player.end():]).strip()
        reason_prefix = ""
        records.append({
            "team_id": team,
            "player_name": f"{player['first'].strip()} {player['last'].replace(',', '').strip()}",
            "status": player["status"], "reason": reason,
        })
    for record in records:
        if match := LIMIT.search(record["reason"]):
            record["minutes_limit"] = int(match[1])
        if re.search(r"two[- ]way", record["reason"], re.I):
            record["assignment"] = "TWO_WAY"
    return records, sorted(complete)


def _legacy_page(lines):
    """Normalize the older name/category/reason/current/previous status table.

    Only use the current designation. Splitting at a status word alone can
    silently fold the injury into a player's name or select the prior status.
    """
    header = next((line for line in lines if "Previous Status" in " ".join(line.split())), None)
    if not header:
        return lines
    columns = [re.search(label, header) for label in
               ("Team", r"Player\s+Name", "Reason", r"Current\s+Status", r"Previous\s+Status")]
    if not all(columns):
        raise ValueError("Unknown legacy injury header")
    team, player, reason, current, previous = [col.start() - 4 for col in columns]
    # The 2019 layout changed twice, dropping Category and moving the
    # current designation from the right of Reason to its left.
    name_end = header.index("Category") - 4 if "Category" in header else min(reason, current)
    reason_end = current if reason < current else previous
    status_end = previous if reason < current else reason
    result = []
    continuing = False
    for raw in lines:
        # Narrow pages split the team across lines at the Team column.
        if result and raw[team:player].strip() and not raw[:team].strip() and not raw[player:].strip():
            full = result[-1][team:player].strip() + " " + raw.strip()
            if full in TEAM_NAMES.values():
                result[-1] = result[-1][:team] + " " + full + " " + result[-1][player:]
                continue
        if continuing and not raw[:reason].strip() and raw[reason:reason_end].strip() and not raw[reason_end:].strip():
            result[-1] += " " + raw.strip()
            continue
        continuing = False
        if raw == header or REPORT_TIME.search(raw) or raw.lstrip().startswith("Page ") or len(raw.rstrip()) <= player:
            result.append(raw)
            continue
        name = raw[player:name_end].strip()
        status = raw[current:status_end].strip()
        if name and "," in name:
            if not re.fullmatch("Out|Doubtful|Questionable|Probable|Available", status, re.I):
                raise ValueError("Missing legacy current status")
            detail = raw[name_end:current] if reason < current else raw[reason:previous]
            raw = f"{raw[:player]} {name} {status} {detail}"
            continuing = True
        elif status and "NOTYETSUBMITTED" not in "".join(raw.upper().split()):
            raise ValueError("Missing legacy player name")
        result.append(raw)
    return result


def parse_pdf(content, game_date):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid NBA injury PDF")
    try:
        reader = PdfReader(io.BytesIO(content))
        created = reader.metadata.creation_date if reader.metadata else None
        pages = []
        for page in reader.pages:
            lines = page.extract_text(extraction_mode="layout").splitlines()
            # NBA draws pages bottom-up. Use header position to detect a change.
            if any(REPORT_TIME.search(line) for line in lines[len(lines) // 2:]):
                lines.reverse()
            pages.extend(_legacy_page(lines))
    except (PyPdfError, OSError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid NBA injury PDF") from exc
    text = "\n".join(pages)
    label = REPORT_TIME.search(text)
    if not label:
        raise ValueError("Missing official report publication time")
    printed = "".join(label[1].split())
    published = datetime.strptime(printed, "%m/%d/%y%I:%M%p").replace(tzinfo=EASTERN)
    # File creation can follow the nominal report minute by several seconds.
    if created and created.tzinfo:
        published = max(created, published)
    if date.fromisoformat(game_date).strftime("%m/%d/%Y") not in text:
        return None
    records, complete = _parse_official_injury_text(text, game_date)
    return {"game_date": game_date, "published_at": published, "records": records,
            "complete_teams": complete}


def fetch_injury_pdf(url, game_date, timeout):
    """A missing or off-date PDF allows the caller to try another slot."""
    try:
        content, _ = get_bytes(url, headers=HEADERS, attempts=1, timeout=timeout)
    except FeedError as exc:
        if getattr(getattr(exc.__cause__, "response", None), "status_code", None) in (403, 404):
            return None
        raise
    fetched = utc_now()
    payload = parse_pdf(content, game_date)
    if payload is None:
        return None
    payload["_artifact"] = dict(source_url=url, content=content, parser_version=PDF_PARSER_VERSION)
    return payload, fetched


def official_injury_snapshot(game_date, report_at=None):
    """Try four recent slots, or request one specified archive slot exactly."""
    day = date.fromisoformat(game_date)
    now = utc_now().astimezone(EASTERN)
    slot = min(now, datetime.combine(day, datetime.max.time(), EASTERN))
    slot = slot.replace(minute=slot.minute // 15 * 15, second=0, microsecond=0)
    if report_at is not None:
        slot = report_at.astimezone(EASTERN)
        if (slot > now or slot.minute % 15 or slot.second or slot.microsecond
                or not day - timedelta(days=1) <= slot.date() <= day):
            raise ValueError("Expected a past quarter-hour slot on the game day or previous day Eastern")
    for offset in range(1 if report_at is not None else 4):
        candidate = slot - timedelta(minutes=offset * 15)
        if candidate.date() < day - timedelta(days=1):
            break
        snapshot = fetch_injury_pdf(PDF_URL.format(candidate), game_date, timeout=10)
        if snapshot is not None:
            return snapshot
    raise FeedError("No official NBA injury report for this slate in the requested slots")


def parse_lineups(payload, game_date, fetched):
    """Read pregame entries only. All players may say Confirmed, including the bench."""
    if not isinstance(payload, dict) or not isinstance(payload.get("games"), list):
        raise ValueError("Malformed NBA lineup response")
    starters, roster = [], []
    for game in payload["games"]:
        if game.get("gameStatus") != 1:
            continue
        # gameStatus can lag behind scheduled tip. Ignore postponed, delayed,
        # and ambiguous entries as well as those whose listed tip has passed.
        label = game.get("gameStatusText", "")
        if not re.fullmatch(r"\d{1,2}:\d{2} [ap]m ET", label, re.I):
            continue
        tip = datetime.strptime(f"{game_date} {label}", "%Y-%m-%d %I:%M %p ET")
        if fetched >= tip.replace(tzinfo=EASTERN):
            continue
        if not re.fullmatch(r"\d{10}", str(game["gameId"])):
            raise ValueError("Invalid NBA game ID")
        if team_id(game["homeTeam"]["teamId"]) == team_id(game["awayTeam"]["teamId"]):
            raise ValueError("Identical home and away teams")
        for side in ("homeTeam", "awayTeam"):
            team = game[side]
            tid = team_id(team["teamId"])
            for player in team.get("players") or []:
                if team_id(player["teamId"]) != tid:
                    raise ValueError("Player and lineup team IDs disagree")
                fields = {
                    "team_id": tid, "player_id": f"nba:{player['personId']}",
                    "player_name": player["playerName"], "game_id": f"nba:{game['gameId']}",
                }
                roster.append({**fields, "status": player.get("rosterStatus")})
                if player.get("position") and player.get("rosterStatus") == "Active":
                    starters.append({**fields, "status": player.get("lineupStatus")})
    if not roster:
        raise FeedError("No pregame NBA lineup records for this slate")
    # No timezone on player timestamps, and no claim of roster completeness.
    return {kind: {"game_date": game_date, "published_at": None, "records": rows}
            for kind, rows in (("rosters", roster), ("lineups", starters))}


def nba_daily_lineups_snapshot(game_date):
    url = LINEUP_URL.format(date.fromisoformat(game_date))
    payload, content, _ = get_json_with_metadata(url, headers=HEADERS, attempts=2, timeout=10)
    fetched = utc_now()
    snapshots = parse_lineups(payload, game_date, fetched)
    for snapshot in snapshots.values():
        snapshot["_artifact"] = {"source_url": url, "content": content,
                                 "parser_version": "nba_daily_lineups_v3"}
    return snapshots, fetched
