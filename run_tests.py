#!/usr/bin/env python
"""Secundo test suite: one command for everything.

    python run_tests.py            # unit + full-stack (in-process) + frontend build
    python run_tests.py --fast     # unit tests only, skips LilyPond/training-heavy ones
    python run_tests.py --live     # also live checks; needs MONGODB_URI / API_URL / SITE_URL

Reads a local .env (git-ignored) so MONGODB_URI etc. never need to be typed or committed.
Exit code is non-zero if any stage fails. Stages:
  1. unit        tests/unit          per-module tests (PLAN.md gates S0-S11)
  2. system      tests/system        real server app + real models: single note, whole line, bad input
  3. frontend    npm run build       the GitHub Pages bundle builds with the configured base path
  4. live        tests/system -k live/atlas   Atlas round-trip, deployed API, deployed site
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.split(" #")[0].strip().strip('"').strip("'"))


def run(name, cmd, env=None):
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    t = time.time()
    code = subprocess.call(cmd, cwd=ROOT, env=env)
    print(f"=== {name}: {'PASS' if code == 0 else 'FAIL'} ({time.time() - t:.0f}s)", flush=True)
    return code == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    load_env()
    py = sys.executable
    results = {}
    unit = [py, "-m", "pytest", "tests/unit", "-q"]
    if a.fast:
        unit += ["-k", "not end_to_end and not render and not smoke and not benchmark"]
    results["unit"] = run("unit", unit)
    if not a.fast:
        env = dict(os.environ)
        if not a.live:                               # keep live checks out unless asked
            for k in ("MONGODB_URI", "API_URL", "SITE_URL"):
                env.pop(k, None)
        results["system"] = run("system", [py, "-m", "pytest", "tests/system", "-q", "-rs"], env)
        npm = shutil.which("npm")
        if npm:
            results["frontend"] = (run("frontend", [npm, "test"]) and run("frontend", [npm, "run", "build"]))
        else:
            print("\n=== frontend: SKIP (npm not installed)")
    if a.live:
        results["live"] = run("live", [py, "-m", "pytest", "tests/system", "-q", "-rs", "-k", "live or atlas"])
    print("\nSUMMARY: " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
