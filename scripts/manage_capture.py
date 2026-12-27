"""Install or remove the current user's NBA collection LaunchAgent on macOS."""
import argparse
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import time

LABEL = "com.kyleskom.nba-capture"
ROOT = Path(__file__).resolve().parents[1]


def configuration(root, python, log):
    return dict(Label=LABEL, ProgramArguments=[str(python), "-u", "-m", "src.forecast.scheduler", "run"],
                WorkingDirectory=str(root), RunAtLoad=True, KeepAlive={"SuccessfulExit": False},
                ThrottleInterval=60, ProcessType="Background", StandardOutPath=str(log),
                StandardErrorPath=str(log))


def activate(domain, service, path, active, unchanged):
    if active and unchanged:
        subprocess.run(["launchctl", "kickstart", "-k", service], check=True)
        return
    if active:
        subprocess.run(["launchctl", "bootout", service], check=True)
    # Removal is asynchronous. launchd can briefly return EIO for the old label.
    for attempt in range(5):
        result = subprocess.run(["launchctl", "bootstrap", domain, str(path)], capture_output=True)
        if result.returncode != 5 or attempt == 4:
            if result.returncode:
                raise SystemExit(result.stderr.decode(errors="replace"))
            return
        time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "remove", "status"])
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("LaunchAgents require macOS. Use python -m src.forecast.scheduler run instead.")
    domain = f"gui/{os.getuid()}"
    service = f"{domain}/{LABEL}"
    path = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    log = Path.home() / "Library/Logs" / (LABEL + ".log")
    existing = None
    if args.action == "status":
        return subprocess.run(["launchctl", "print", service]).returncode
    if path.exists():
        existing = plistlib.loads(path.read_bytes())
        if existing.get("Label") != LABEL or existing.get("WorkingDirectory") != str(ROOT):
            parser.error("Another installation owns this agent")
    active = subprocess.run(["launchctl", "print", service], capture_output=True).returncode == 0
    if active and not path.exists():
        parser.error("An unmanaged service already uses this label")
    if args.action == "install":
        # Validate dependencies, the calendar and the database before switching.
        subprocess.run([sys.executable, "-m", "src.forecast.scheduler", "start"],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        path.parent.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        config = configuration(ROOT, sys.executable, log)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(plistlib.dumps(config))
        temp.replace(path)
        activate(domain, service, path, active, existing == config)
        print(f"Installed {path}\nLog {log}")
    else:
        if active:
            subprocess.run(["launchctl", "bootout", service], check=True)
        path.unlink(missing_ok=True)
        print("Removed collector. Saved observations and pilot dates are preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
