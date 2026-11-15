"""Verify Week 10 tests, real saved predictions, UI interactions and HTTP startup.

Use --reproduce for one isolated repeat of the offline tuning workflow. This
script never overwrites upstream data or the general Week 5 verification report.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from positional_adaptability.core import ROOT, sha256, write_json
from positional_adaptability.dashboard.data import load_artifacts, player_options
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET
from positional_adaptability.modeling.evaluation import METRICS, calculate_metrics


def execute(command):
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return {
        "command": command,
        "returncode": result.returncode,
        "output": (result.stdout + result.stderr).strip(),
    }


def http_smoke(logs):
    """Start and stop only this subprocess; test health and the served entry HTML."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]
    result = {"command": command, "health": False, "html": False}
    with (logs / "streamlit-server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/_stcore/health", timeout=1
                    ) as response:
                        result["health"] = (
                            response.status == 200 and response.read().strip() == b"ok"
                        )
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
                        result["html"] = (
                            response.status == 200 and b"<html" in response.read().lower()
                        )
                    break
                except OSError:
                    time.sleep(0.25)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        result["owned_process_stopped"] = process.poll() is not None
    return result


def real_ui_smoke(data):
    os.environ.pop("FOOTBALL_OUTPUT_ROOT", None)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    checks = {"explorer": not app.exception and not app.error and len(app.get("plotly_chart")) >= 2}
    widget = next(widget for widget in app.selectbox if widget.label == "Prediction model")
    widget.set_value("logistic_regression").run()
    checks["logistic_explanation"] = (
        not app.exception and not app.error and len(app.get("plotly_chart")) == 3
    )
    test = data["observations"].query("partition == 'test'")
    player = player_options(test).iloc[1][GROUP]
    app.selectbox(key="primary_player").set_value(player).run()
    checks["player_switch"] = not app.exception and not app.error
    app.checkbox(key="enable_comparison").set_value(True).run()
    checks["two_player_comparison"] = (
        not app.exception and not app.error and len(app.get("plotly_chart")) == 4
    )
    app.sidebar.radio[0].set_value("Model Performance").run()
    checks["performance"] = (
        not app.exception and not app.error and len(app.get("plotly_chart")) == 4
    )
    app.sidebar.radio[0].set_value("About the Project").run()
    checks["about"] = not app.exception and not app.error
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    logs = ROOT / "outputs/logs/week10"
    logs.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="verification-", dir=logs))
    checks = {}
    for name, command in {
        "lint": [sys.executable, "-m", "ruff", "check", "."],
        "format": [sys.executable, "-m", "ruff", "format", "--check", "."],
        "tests": [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(temp / "pytest"),
        ],
    }.items():
        checks[name] = execute(command)
        print(f"{name}: {checks[name]['output']}", flush=True)
    outputs = ROOT / "outputs"
    reports = outputs / "reports/week10"
    data = load_artifacts(outputs)
    config = json.loads((reports / "configuration.json").read_text(encoding="utf-8"))
    checks["inputs_unchanged"] = all(
        sha256(ROOT / p) == digest for p, digest in config["input_sha256"].items()
    )
    checks["code_matches_training"] = all(
        sha256(ROOT / p) == digest for p, digest in config["code_sha256"].items()
    )
    observations = data["observations"]
    train, test = [observations[observations.partition.eq(part)] for part in ["train", "test"]]
    checks["players_disjoint"] = not set(train[GROUP]) & set(test[GROUP])
    metrics = pd.read_csv(reports / "test_metrics.csv")
    checks["saved_predictions"] = {}
    for name, bundle in data["models"].items():
        variant = "tuned_" + bundle["probability_method"]
        predictor = bundle["predictor"]
        prediction = predictor.predict(test[FEATURES])
        actual, _, _ = calculate_metrics(test[TARGET], prediction, list(predictor.classes_))
        expected = metrics[metrics.model.eq(name) & metrics.variant.eq(variant)].iloc[0]
        stored = pd.read_csv(outputs / f"models/week10/test_predictions_{name}_{variant}.csv")
        checks["saved_predictions"][name] = {
            "metrics": bool(
                np.allclose([actual[m] for m in METRICS], expected[METRICS].to_numpy(float))
            ),
            "labels": bool(np.array_equal(stored.predicted, prediction)),
            "probabilities": bool(
                np.allclose(
                    stored[["probability_" + c for c in predictor.classes_]],
                    predictor.predict_proba(test[FEATURES]),
                )
            ),
            "row_ids": bool(np.array_equal(stored.observation_id, test.observation_id)),
        }
    week9 = pd.read_csv(outputs / "reports/week9/test_metrics.csv").set_index("model")
    checks["week9_baselines_reproduced"] = all(
        np.allclose(row[METRICS].to_numpy(float), week9.loc[row.model, METRICS].to_numpy(float))
        for _, row in metrics[metrics.variant.eq("baseline")].iterrows()
    )
    checks["real_data_ui"] = real_ui_smoke(data)
    try:
        checks["http_startup"] = http_smoke(temp)
    except OSError as error:
        checks["http_startup"] = {"health": False, "html": False, "error": str(error)}
    if args.reproduce:
        repeated = temp / "reproduction"
        checks["reproduction_command"] = execute(
            [sys.executable, "scripts/tune_models.py", "--output-root", str(repeated)]
        )
        print(f"reproduction: exit {checks['reproduction_command']['returncode']}", flush=True)
        compared = {}
        if checks["reproduction_command"]["returncode"] == 0:
            for path in sorted((repeated / "models/week10").iterdir()):
                original = outputs / path.relative_to(repeated)
                compared[path.relative_to(repeated).as_posix()] = sha256(path) == sha256(original)
            for path in sorted((repeated / "reports/week10").glob("*.csv")):
                original = outputs / path.relative_to(repeated)
                a, b = pd.read_csv(path), pd.read_csv(original)
                # Wall-clock timing is not a reproducible research measurement.
                columns = [c for c in a if not c.endswith("_time")]
                try:
                    pd.testing.assert_frame_equal(
                        a[columns], b[columns], check_exact=False, rtol=1e-10, atol=1e-12
                    )
                    compared[path.name] = True
                except AssertionError:
                    compared[path.name] = False
        checks["reproduction_comparisons"] = compared
    checks["all_checks_passed"] = (
        all(checks[n]["returncode"] == 0 for n in ["lint", "format", "tests"])
        and all(
            checks[n]
            for n in [
                "inputs_unchanged",
                "code_matches_training",
                "players_disjoint",
                "week9_baselines_reproduced",
            ]
        )
        and all(all(v.values()) for v in checks["saved_predictions"].values())
        and all(checks["real_data_ui"].values())
        and checks["http_startup"]["health"]
        and checks["http_startup"]["html"]
        and (
            not args.reproduce
            or (
                checks["reproduction_command"]["returncode"] == 0
                and bool(checks["reproduction_comparisons"])
                and all(checks["reproduction_comparisons"].values())
            )
        )
    )
    clean = json.loads(json.dumps(checks).replace(str(ROOT).replace("\\", "\\\\"), "<repository>"))
    write_json(reports / "execution_checks.json", clean)
    print(
        json.dumps(
            {
                key: value
                for key, value in checks.items()
                if key not in {"tests", "lint", "format", "reproduction_command"}
            },
            default=str,
        ),
        flush=True,
    )
    return 0 if checks["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
