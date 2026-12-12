"""Run metadata: every trained model gets a JSON file next to it with the exact command,
configuration, seed, package versions and git commit used to produce it."""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

PACKAGES = ("gymnasium", "stable-baselines3", "torch", "numpy", "scipy", "pandas", "optuna")


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except Exception:
        return "unknown"


def versions():
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def write_runinfo(path, **fields):
    info = dict(fields, command=" ".join(sys.argv), git_commit=git_commit(), versions=versions(),
                finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with open(path, "w") as f:
        json.dump(info, f, indent=2, default=str)
