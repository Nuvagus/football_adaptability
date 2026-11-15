"""Reproducible offline Week 9 observed-position training and evaluation."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq

from positional_adaptability.core import ROOT, load_config, sha256, write_json
from positional_adaptability.features.aggregate import KEY
from positional_adaptability.features.per90_features import event_coverage, prepare_per90
from positional_adaptability.modeling.data import (
    FEATURES,
    TARGET,
    build_dataset,
    feature_inventory,
    select_features,
    verify_observed_labels,
)
from positional_adaptability.modeling.evaluation import evaluate_models, feature_effects
from positional_adaptability.modeling.models import make_models
from positional_adaptability.modeling.reporting import (
    class_distribution,
    plot_results,
    write_report,
)
from positional_adaptability.modeling.splits import make_splits
from positional_adaptability.processing.positions import taxonomy


def load_inputs(root):
    """Recalculate with reviewed Week 8 functions, avoiding stale derived files."""
    base = root / "data/processed"
    paths = [
        base / "research/events_player_match_clean.parquet",
        base / "research/player_match_positions.parquet",
        root / "config/pipeline.yaml",
        root / "config/positions.yaml",
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing required input: {path}. Run scripts/preprocess_data.py first."
            )
    original = pd.read_parquet(paths[0])
    coverage = {}
    for source in sorted(original.source.unique()):
        if source not in {"statsbomb", "wyscout"}:
            raise ValueError(f"Unreviewed event provider: {source}")
        path = base / source / "events_normalized.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing event coverage input: {path}")
        paths.append(path)
    hashes = {p.relative_to(root).as_posix(): sha256(p) for p in paths}
    for source in sorted(original.source.unique()):
        print(f"Reusing Week 8 event coverage/rate validation for {source}...", flush=True)
        events = pd.read_parquet(
            base / source / "events_normalized.parquet",
            columns=KEY + ["raw_event_id", "period", "event_type", "raw_payload_json"],
        )
        coverage[source] = event_coverage(events, source)
    frame = prepare_per90(original, load_config("pipeline", root), coverage)
    return frame, pd.read_parquet(paths[1]), hashes


def run(root=ROOT, output_root=None):
    root = Path(root).resolve()
    outputs = Path(output_root).resolve() if output_root else root / "outputs"
    reports, figures, models = [
        outputs / folder / "week9" for folder in ["reports", "figures", "models"]
    ]
    # A separate output root also isolates row-level reproduction artifacts.
    local = outputs / "local/week9" if output_root else root / "data/processed/research/week9"
    cfg = load_config("modeling", root)
    frame, intervals, hashes = load_inputs(root)
    hashes["config/modeling.yaml"] = sha256(root / "config/modeling.yaml")
    cohort, eligibility, quality = build_dataset(
        frame, load_config("pipeline", root), cfg["minimum_class_players"]
    )
    verify_observed_labels(cohort, intervals)
    train_idx, test_idx, cv, manifest, split = make_splits(cohort, cfg)
    train, test = [cohort.iloc[idx].reset_index(drop=True) for idx in [train_idx, test_idx]]
    classes = [c for c in taxonomy()[0]["classes"] if c in set(cohort[TARGET])]
    templates = make_models(cfg)
    result = evaluate_models(
        templates,
        select_features(train),
        train[TARGET],
        select_features(test),
        test[TARGET],
        cv,
        classes,
    )
    for directory in [reports, figures, models, local]:
        directory.mkdir(parents=True, exist_ok=True)
    inventory = []
    for path in sorted((root / "data/processed").rglob("*.parquet")):
        if "week9" in path.parts:
            continue
        meta = pq.ParquetFile(path)
        inventory.append(
            {
                "dataset": path.relative_to(root).as_posix(),
                "rows": meta.metadata.num_rows,
                "columns": len(meta.schema_arrow.names),
            }
        )
    pd.DataFrame(inventory).to_csv(reports / "dataset_inventory.csv", index=False)
    feature_inventory(frame, cohort, train, test).to_csv(
        reports / "feature_inventory.csv", index=False
    )
    manifest.to_csv(local / "split_manifest.csv", index=False)
    eligibility.to_csv(local / "eligibility_audit.csv", index=False)
    pd.concat([manifest, select_features(cohort)], axis=1).to_parquet(
        local / "training_dataset.parquet", index=False
    )
    distribution = class_distribution(cohort, train, test, classes)
    distribution.to_csv(reports / "class_distribution.csv", index=False)
    # Actual per-fold class support is exported, not just an integrity assertion.
    fold_counts = []
    for fold, (fit, valid) in enumerate(cv):
        for partition, idx in [("fit", fit), ("validation", valid)]:
            part = train.iloc[idx]
            for label in classes:
                group = part[part[TARGET].eq(label)]
                fold_counts.append(
                    {
                        "fold": fold,
                        "partition": partition,
                        "class": label,
                        "rows": len(group),
                        "players": group.canonical_player_id.nunique(),
                    }
                )
    pd.DataFrame(fold_counts).to_csv(reports / "cv_class_support.csv", index=False)
    for key, name in [
        ("metrics", "test_metrics"),
        ("per_class", "per_class_metrics"),
        ("cv", "cv_metrics"),
    ]:
        result[key].to_csv(reports / f"{name}.csv", index=False)
    artifacts = []
    for name, fitted in result["fitted"].items():
        destination = models / f"{name}.joblib"
        joblib.dump(fitted, destination, compress=3)
        artifacts.append(
            {
                "model": name,
                "file": f"models/week9/{destination.name}",
                "sha256": sha256(destination),
                "bytes": destination.stat().st_size,
                "fit_partition": "train",
                "fit_rows": len(train),
            }
        )
        pd.DataFrame(
            result["confusion"][name], index=pd.Index(classes, name="observed"), columns=classes
        ).to_csv(reports / f"confusion_{name}.csv")
        pd.concat(
            [test[KEY + ["canonical_player_id"]], result["predictions"][name]], axis=1
        ).to_csv(local / f"test_predictions_{name}.csv", index=False)
    effects = feature_effects(result["fitted"])
    effects.to_csv(reports / "feature_effects.csv", index=False)
    figure_files = plot_results(result, distribution, effects, classes, figures)
    write_report(
        reports / "technical_report.md",
        quality,
        split,
        result,
        distribution,
        effects,
        cfg,
        figure_files,
    )
    write_json(reports / "data_quality.json", quality)
    write_json(reports / "split_integrity.json", split)
    write_json(reports / "model_artifacts.json", artifacts)
    configuration = {
        "task": "same-match observed-position classification; not validated adaptability",
        "settings": cfg,
        "eligibility_settings": {
            k: load_config("pipeline", root)[k]
            for k in ["minimum_minutes", "minimum_dominant_position_share"]
        },
        "features": FEATURES,
        "class_order": classes,
        "target": TARGET,
        "input_sha256": hashes,
        "code_sha256": {
            p.relative_to(root).as_posix(): sha256(p) for p in sorted((root / "src").rglob("*.py"))
        },
        "python": platform.python_version(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "pyarrow",
                "matplotlib",
                "scikit-learn",
                "scipy",
                "joblib",
                "threadpoolctl",
            ]
        },
        "estimator_parameters": {
            n: m.named_steps["classifier"].get_params() for n, m in templates.items()
        },
        "preprocessing": "Pipeline: training median imputer (drop all-missing fitting columns); training StandardScaler for logistic regression only",
        "split_manifest_sha256": sha256(local / "split_manifest.csv"),
        "inputs_unchanged": all(sha256(root / p) == value for p, value in hashes.items()),
        "labels_verified_against_intervals": True,
    }
    if not configuration["inputs_unchanged"]:
        raise ValueError("Upstream inputs changed during model training")
    write_json(reports / "configuration.json", configuration)
    print(result["metrics"].to_string(index=False), flush=True)
    print(json.dumps({"reports": str(reports), "models": str(models), "local_data": str(local)}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, help="Separate outputs directory for a reproduction run"
    )
    args = parser.parse_args()
    run(output_root=args.output_root)


if __name__ == "__main__":
    main()
