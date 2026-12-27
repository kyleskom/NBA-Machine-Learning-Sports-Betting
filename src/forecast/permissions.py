"""Check proposed private research uses against the free data source register."""
import argparse
import json

from . import ROOT

REGISTER = "docs/data-sources.json"
USES = ("archive", "train", "paper", "redistribute")


def load(root=ROOT):
    document = json.loads((root / REGISTER).read_text(encoding="utf-8"))
    sources = document.get("sources") if isinstance(document, dict) else None
    if not isinstance(sources, dict) or not sources or document.get("version") != 1:
        raise ValueError("Missing or unsupported data source register")
    for key, record in sources.items():
        if not isinstance(record, dict):
            raise ValueError(f"Invalid data source: {key}")
        evidence, uses = record.get("evidence"), record.get("uses")
        if (not key or not all(isinstance(record.get(k), str) and record[k].strip()
                               for k in ("name", "notes"))
                or record.get("access") not in ("free", "restricted", "unverified")
                or not isinstance(evidence, list) or not evidence
                or not all(isinstance(item, str) and item.strip() for item in evidence)
                or not isinstance(uses, dict) or set(uses) != set(USES)
                or any(status not in ("allowed", "restricted", "unverified") for status in uses.values())):
            raise ValueError(f"Incomplete data source: {key}")
    return sources


def permitted(record, use):
    return record["access"] == "free" and record["uses"].get(use) == "allowed"


def require_free(sources, ids, use):
    """Require explicit permission from every input, including upstream sources."""
    ids = list(ids)
    if use not in USES or not ids:
        raise ValueError("Specify a supported purpose and its data sources")
    blocked = []
    for key in ids:
        entry = sources.get(key)
        if entry is None:
            blocked.append(f"{key} (unknown source)")
        elif not permitted(entry, use):
            blocked.append(f"{key} (access={entry['access']}, {use}={entry['uses'][use]})")
    if blocked:
        raise PermissionError("Blocked by free data policy: " + ", ".join(blocked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("use", choices=USES)
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()
    try:
        sources = load()
        require_free(sources, args.sources, args.use)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for key in args.sources:
        print(f"{key} ({args.use}): {sources[key]['notes']}")


if __name__ == "__main__":
    main()
