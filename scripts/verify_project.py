"""Record real local check results. Does not download football data or publish anything."""

import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    result = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return {"returncode": result.returncode, "output": (result.stdout + result.stderr).strip()}


def main():
    results = {"python": platform.python_version()}
    for name, args in {
        "lint": ["ruff", "check", "."],
        "format": ["ruff", "format", "--check", "."],
        "tests": ["pytest", "-q"],
    }.items():
        results[name] = run([sys.executable, "-m", *args])
        print(name, results[name]["output"])
    tracked = run(["git", "ls-files"])["output"].splitlines()
    candidates = set(tracked) | set(
        run(["git", "ls-files", "--others", "--exclude-standard"])["output"].splitlines()
    )
    forbidden = []
    suspicious = []
    pattern = re.compile(
        r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
    )
    for relative in sorted(candidates):
        path = ROOT / relative
        if not path.is_file():
            continue
        if (
            (
                relative.startswith(
                    ("data/raw/", "data/interim/", "data/processed/", "data/external/")
                )
                and path.name != ".gitkeep"
            )
            or path.name in {".env", "kaggle.json", "access_token"}
            or path.suffix in {".pem", ".key"}
        ):
            forbidden.append(relative)
        if path.stat().st_size > 5_000_000:
            forbidden.append(relative)
        if path.stat().st_size < 5_000_000 and path.suffix not in {".png", ".jpg", ".pdf"}:
            if pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                suspicious.append(relative)
    results["git_file_checks"] = {
        "forbidden_paths": forbidden,
        "possible_credentials": suspicious,
        "checked_tracked_and_unignored_files": len(candidates),
    }
    executable = shutil.which("gh")
    results["github"] = {
        "cli_available": bool(executable),
        "pushed": False,
        "reason": "No publication performed by verification script",
    }
    if executable:
        auth = run([executable, "auth", "status"])
        results["github"]["authenticated"] = auth["returncode"] == 0
    else:
        results["github"]["reason"] = (
            "GitHub CLI unavailable; authentication cannot be checked; local work complete"
        )
    results["all_checks_passed"] = (
        all(results[n]["returncode"] == 0 for n in ["lint", "format", "tests"])
        and not forbidden
        and not suspicious
    )
    target = ROOT / "outputs/reports/verification.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if results["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
