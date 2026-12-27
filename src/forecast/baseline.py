"""Verify the Phase 1 evidence offline and optionally preserve a private snapshot."""
import argparse
from contextlib import closing, contextmanager, ExitStack
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess

from src.Utils import Expected_Value
from src.Utils.Data_Validation import audit_databases
from . import ROOT, capture, closing_study, permissions, prospective, research, study, train
from .baseline_replay import verify_replays

LOCK = "docs/baselines/phase-1.json"
REGISTRATION = "docs/closing-study/registration.json"
ARCHIVE = "Data/market-study.csv.gz"
MARKETS = "Data/market_observations.sqlite"
LOCAL_DATABASES = (MARKETS, "Data/player_observations.sqlite", "Data/paper.sqlite")
LOCAL = (*LOCAL_DATABASES, "Data/Backtests/forecast/predictions.csv",
         "Data/Backtests/closing-study/decisions.csv")
FORWARD = "Models/candidates/forward"
SNAPSHOTS = "Data/Backtests/baselines"


def digest(path, stream=None):
    if stream is not None:
        stream.seek(0)
        return file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def policy():
    """Version decision rules independently of fitted parameters and data."""
    functions = (Expected_Value.net_odds, Expected_Value.edge, train.signal, train.profit,
                 study.odds, study.policy, capture.select_price, capture.transition, capture.record,
                 prospective.eligible, prospective.record, prospective.grade)
    rules = dict(minimum_ev=train.MIN_EDGE, stress=study.COST, paper=capture.POLICY,
                 forward=prospective.RULE, arms=prospective.ARMS,
                 implementation_sha256=fingerprint([inspect.getsource(f) for f in functions]))
    return dict(rules, sha256=fingerprint(rules))


def runtime(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = dirty = None
    files = [root / "main.py", root / "Flask/app.py", *(root / "src").rglob("*.py")]
    code = {file.relative_to(root).as_posix(): digest(file) for file in files}
    packages = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "tensorflow", "xgboost"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return dict(revision=revision, dirty=dirty, code_sha256=fingerprint(code), python=platform.python_version(),
                system=platform.system(), machine=platform.machine(), sqlite=sqlite3.sqlite_version,
                packages=packages)


def trial(root, archive_hash):
    registration = read(root / REGISTRATION)
    rows, features = research.frozen(root / ARCHIVE)
    schema = list(closing_study.adjusted(features))
    slates = registration["slates"]
    key = registration["trial"]
    if (registration["real_money"] != "PASS" or set(registration["arms"]) != set(prospective.ARMS)
            or sum(slates.values()) != 110 or rows.Date.max() != registration["trained_through"]):
        raise ValueError("Inconsistent Phase 1 registration")
    result = dict(trial=key, slates=len(slates), enrolled=sum(slates.values()), training_start=rows.Date.min(),
                  through=rows.Date.max(), training_games=len(rows), columns=schema, data_sha256=archive_hash,
                  bundle="unavailable")
    db = root / MARKETS
    directory = root / FORWARD
    if db.is_file():
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_trial'").fetchone():
                spec = prospective.load(con, directory)
                if (spec["key"] != key or spec["started_at"] != registration["started"]
                        or spec["data_sha256"] != archive_hash or spec["columns"] != schema
                        or spec["games"] != len(rows) or spec["through"] != rows.Date.max()
                        or {d: len(games) for d, games in spec["cohort"].items()} != slates):
                    raise ValueError("Local trial does not match the registration and training archive")
                return dict(result, bundle="verified", files=len(spec["files"]),
                            model_sha256=fingerprint([spec["models"], spec["files"]]))
    if (directory / key).exists():
        raise ValueError("Forward weights exist without their trial registration")
    return result


def source_review(root):
    sources = permissions.load(root)
    eligible = {use: [k for k, record in sources.items() if permissions.permitted(record, use)]
                for use in permissions.USES}
    inputs = dict(default=["dataset", "odds_data", "team_data", "model_bundles"],
                  forward=["market_study", "player_observations", "market_observations",
                           "schedule_csv", "model_bundles"])
    blocked = {model: {use: sorted(set(ids) - set(eligible[use])) for use in ("train", "paper")}
               for model, ids in inputs.items()}
    return dict(register_sha256=digest(root / permissions.REGISTER), free_sources=eligible,
                inputs=inputs, blocked_inputs=blocked, promotion="blocked", real_money="PASS")


def quality(root):
    """Keep historical defects visible even when every byte reproduces."""
    result = audit_databases(root / "Data")
    return dict(status="failed" if result["issues"] else "passed",
                game_rows=result["game_rows_checked"], snapshot_dates=len(result["team_snapshot_dates_checked"]),
                issue_counts=result["issue_counts"])


def checked_path(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or path.resolve() != path:
        raise ValueError(f"Unsafe or linked evidence path: {name}")
    return path


@contextmanager
def stable_database(path):
    """Hold a shared read lock so the copy preserves the exact SQLite bytes."""
    # Closing another descriptor for the same inode can release POSIX locks.
    # Use this stream for both hashing and copying until the transaction ends.
    with path.open("rb") as stream:
        header = stream.read(20)
        if (header[18:20] != b"\x01\x01"
                or any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))):
            raise ValueError(f"Need a quiescent rollback-mode database without sidecars: {path.name}")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
            con.execute("BEGIN")
            con.execute("SELECT count(*) FROM sqlite_master").fetchone()
            if not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                raise ValueError(f"Database replaced: {path.name}")
            yield stream


def local_files(root):
    files = {name for name in LOCAL if (root / name).exists()}
    key = read(root / REGISTRATION)["trial"]
    weights = root / FORWARD / key
    studies = [root / "Data/Backtests" / name for name in
               ("forecast", "closing-study", "lineup-study", "news-study")]
    for folder in [weights, *studies]:
        for path in folder.rglob("*"):
            if path.is_file() and (folder == weights or path.suffix in (".csv", ".json")):
                files.add(path.relative_to(root).as_posix())
    return sorted(files)


def check_files(root, files, streams=None):
    for name, expected in files.items():
        if digest(checked_path(root, name), (streams or {}).get(name)) != expected:
            raise ValueError(f"Evidence differs: {name}")


def audit(root, lock, streams):
    tracked = lock["files"]
    rules = policy()
    if lock["version"] != 1 or rules["sha256"] != lock["policy_sha256"]:
        raise ValueError("Unsupported baseline or changed v1 decision policy")
    check_files(root, tracked, streams)
    local = local_files(root)
    if any(name.endswith(".sqlite") and name not in streams for name in local):
        raise ValueError("Local database appeared during audit")
    files = {**tracked, **{name: digest(checked_path(root, name), streams.get(name))
                          for name in [LOCK, permissions.REGISTER, *local]}}
    model = read(root / "Models/forecast.json")
    default = dict(model_sha256=fingerprint([model["moneyline"], model["totals"]]),
                   data_sha256=model["data_sha256"],
                   columns={k: model[k]["columns"] for k in ("moneyline", "totals")})
    forward = trial(root, files[ARCHIVE])
    if forward["bundle"] == "verified" and forward["model_sha256"] != lock["forward_model_sha256"]:
        raise ValueError("Forward model fingerprint differs from reviewed bundle")
    replays = verify_replays(root)
    return dict(version=1, created=datetime.now(timezone.utc).isoformat(),
                reviewed_revision=lock["reviewed_revision"], runtime=runtime(root), policy=rules,
                sources=source_review(root), stored_data=quality(root),
                default=dict(default, **replays["default"]), forward=forward,
                closing_study=replays["closing_study"], local=local,
                missing_local=sorted(set(LOCAL) - set(local)), files=files)


def snapshot_dir(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
        raise ValueError("Use a simple snapshot name with letters, digits, underscores or dashes")
    return checked_path(root, f"{SNAPSHOTS}/{name}")


def save(directory, root, report, streams):
    """Reserve a new directory and publish the manifest only after checking every copy."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in report["files"]:
        target = checked_path(directory, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in streams:
            streams[name].seek(0)
            with target.open("xb") as output:
                shutil.copyfileobj(streams[name], output)
        else:
            shutil.copyfile(checked_path(root, name), target)
    check_files(directory, report["files"])
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "manifest.sha256").write_text(digest(manifest) + "\n", encoding="ascii")


def verify(directory):
    manifest = checked_path(directory, "manifest.json")
    checksum = checked_path(directory, "manifest.sha256")
    if digest(manifest) != checksum.read_text(encoding="ascii").strip():
        raise ValueError("Snapshot manifest changed")
    report = read(manifest)
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() or p.is_symlink()}
    if report["version"] != 1 or actual != set(report["files"]) | {"manifest.json", "manifest.sha256"}:
        raise ValueError("Incomplete or unexpected snapshot inventory")
    check_files(directory, report["files"])
    return report


def run(root, command, name=None):
    if command == "verify":
        return verify(snapshot_dir(root, name))
    lock = read(root / LOCK)
    with ExitStack() as stack:
        streams = {}
        for file in [*lock["files"], *LOCAL_DATABASES]:
            if file.endswith(".sqlite") and (root / file).exists():
                streams[file] = stack.enter_context(stable_database(checked_path(root, file)))
        report = audit(root, lock, streams)
        if command == "snapshot":
            save(snapshot_dir(root, name), root, report, streams)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check the reviewed files and replay available results")
    for command in ("snapshot", "verify"):
        commands.add_parser(command).add_argument("name")
    args = parser.parse_args()
    try:
        report = run(ROOT, args.command, getattr(args, "name", None))
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
