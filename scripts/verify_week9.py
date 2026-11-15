"""Record Week 9 checks without rewriting the pre-existing general verification report."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from positional_adaptability.core import ROOT, sha256, write_json
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET
from positional_adaptability.modeling.evaluation import METRICS, calculate_metrics


def execute(args):
    result = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return {
        "command": args,
        "returncode": result.returncode,
        "output": (result.stdout + result.stderr).strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="Also rerun the complete real-data workflow in an isolated output directory",
    )
    args = parser.parse_args()
    logs = ROOT / "outputs/logs/week9"
    logs.mkdir(parents=True, exist_ok=True)
    checks = {}
    temp = Path(tempfile.mkdtemp(prefix="verification-", dir=logs))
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
    reports = ROOT / "outputs/reports/week9"
    local = ROOT / "data/processed/research/week9"
    dataset = pd.read_parquet(local / "training_dataset.parquet")
    test = dataset[dataset.partition.eq("test")].reset_index(drop=True)
    config = json.loads((reports / "configuration.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(reports / "test_metrics.csv").set_index("model")
    checks["inputs_match_recorded_hashes"] = all(
        sha256(ROOT / p) == digest for p, digest in config["input_sha256"].items()
    )
    checks["code_matches_recorded_hashes"] = all(
        sha256(ROOT / p) == digest for p, digest in config["code_sha256"].items()
    )
    checks["player_overlap"] = len(
        set(test[GROUP]) & set(dataset.loc[dataset.partition.eq("train"), GROUP])
    )
    checks["saved_models"] = {}
    for name in metrics.index:
        model = joblib.load(ROOT / f"outputs/models/week9/{name}.joblib")
        prediction = model.predict(test[FEATURES])
        recorded = pd.read_csv(local / f"test_predictions_{name}.csv")
        actual, _, _ = calculate_metrics(test[TARGET], prediction, config["class_order"])
        checks["saved_models"][name] = {
            "predictions_match": bool(np.array_equal(prediction, recorded.predicted_position)),
            "metrics_match": bool(
                np.allclose(
                    [actual[m] for m in METRICS], metrics.loc[name, METRICS].to_numpy(dtype=float)
                )
            ),
            "probabilities_match": bool(
                np.allclose(
                    model.predict_proba(test[FEATURES]),
                    recorded[["probability_" + c for c in model.classes_]],
                )
            ),
        }
    if args.reproduce:
        repeated = temp / "reproduction"
        checks["reproduction_command"] = execute(
            [sys.executable, "scripts/train_models.py", "--output-root", str(repeated)]
        )
        comparisons = {}
        if checks["reproduction_command"]["returncode"] == 0:
            for folder in ["reports", "figures", "models"]:
                for path in sorted((repeated / folder / "week9").iterdir()):
                    relative = path.relative_to(repeated)
                    comparisons[relative.as_posix()] = sha256(path) == sha256(
                        ROOT / "outputs" / relative
                    )
            for path in sorted((repeated / "local/week9").iterdir()):
                comparisons["local/" + path.name] = sha256(path) == sha256(local / path.name)
        checks["reproduction_byte_comparisons"] = comparisons
        print(
            f"reproduction: {len(comparisons)} files compared; {sum(comparisons.values())} identical",
            flush=True,
        )
    checks["all_checks_passed"] = (
        all(checks[name]["returncode"] == 0 for name in ["lint", "format", "tests"])
        and checks["inputs_match_recorded_hashes"]
        and checks["code_matches_recorded_hashes"]
        and checks["player_overlap"] == 0
        and all(all(values.values()) for values in checks["saved_models"].values())
        and (
            not args.reproduce
            or (
                checks["reproduction_command"]["returncode"] == 0
                and bool(checks["reproduction_byte_comparisons"])
                and all(checks["reproduction_byte_comparisons"].values())
            )
        )
    )
    serialized = json.loads(
        json.dumps(checks).replace(str(ROOT).replace("\\", "\\\\"), "<repository>")
    )
    write_json(reports / "execution_checks.json", serialized)
    print(f"all_checks_passed: {checks['all_checks_passed']}")
    return 0 if checks["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
