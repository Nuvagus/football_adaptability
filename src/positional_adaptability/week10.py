"""Reproducible offline tuning, calibration, evaluation and dashboard artifacts."""

import argparse
import importlib.metadata
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from positional_adaptability.core import ROOT, load_config, sha256, write_json
from positional_adaptability.dashboard.data import MODEL_NAMES, build_observations
from positional_adaptability.dashboard.explanations import reference_statistics
from positional_adaptability.modeling.data import (
    FEATURES,
    GROUP,
    TARGET,
    build_dataset,
    select_features,
    verify_observed_labels,
)
from positional_adaptability.modeling.evaluation import METRICS, calculate_metrics, feature_effects
from positional_adaptability.modeling.models import make_models
from positional_adaptability.modeling.probability import probability_metrics
from positional_adaptability.modeling.reporting import class_distribution
from positional_adaptability.modeling.splits import grouped_folds, make_splits
from positional_adaptability.modeling.tuning import (
    calibrated,
    compare_calibration,
    make_search,
    search_table,
)
from positional_adaptability.week9 import load_inputs


def run(root=ROOT, output_root=None):
    started = time.monotonic()
    root = Path(root).resolve()
    outputs = Path(output_root).resolve() if output_root else root / "outputs"
    reports, models = outputs / "reports/week10", outputs / "models/week10"
    for directory in [reports, models]:
        directory.mkdir(parents=True, exist_ok=True)
    # Invalidate the completion marker before overwriting any artifacts.
    manifest_path = reports / "artifact_manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()
    cfg, baseline_cfg = load_config("tuning", root), load_config("modeling", root)
    frame, intervals, hashes = load_inputs(root)
    registry_path = root / "data/processed/research/player_identity_map.parquet"
    for path in [registry_path, root / "config/tuning.yaml", root / "config/modeling.yaml"]:
        hashes[path.relative_to(root).as_posix()] = sha256(path)
    cohort, audit, quality = build_dataset(
        frame, load_config("pipeline", root), baseline_cfg["minimum_class_players"]
    )
    verify_observed_labels(cohort, intervals)
    train_idx, test_idx, cv, manifest, split = make_splits(cohort, baseline_cfg)
    observations = build_observations(cohort, manifest, pd.read_parquet(registry_path))
    # Sorting by the same KEY in build_dataset/build_observations preserves split indices.
    if not np.array_equal(observations[GROUP], cohort[GROUP]) or not np.array_equal(
        observations.match_id, cohort.match_id
    ):
        raise ValueError("Observation order changed during identity mapping")
    train, test = [observations.iloc[idx].reset_index(drop=True) for idx in [train_idx, test_idx]]
    x_train, x_test = select_features(train), select_features(test)
    y_train, y_test = train[TARGET], test[TARGET]
    classes = sorted(cohort[TARGET].unique())
    observations.to_parquet(models / "observations.parquet", index=False)
    reference_statistics(train).to_parquet(models / "references.parquet", index=False)
    manifest.to_csv(models / "split_manifest.csv", index=False)
    audit.to_csv(models / "eligibility_audit.csv", index=False)
    class_distribution(cohort, cohort.iloc[train_idx], cohort.iloc[test_idx], classes).to_csv(
        reports / "class_distribution.csv", index=False
    )
    write_json(reports / "data_quality.json", quality)
    write_json(reports / "split_integrity.json", split)
    templates = make_models(baseline_cfg)
    selected, fitted, all_metrics, all_per_class, curves, selection_rows, folds_rows, multi_rows = (
        {},
        {},
        [],
        [],
        [],
        [],
        [],
        [],
    )
    multiposition = observations.groupby(GROUP)[TARGET].nunique()
    multi_test = test[GROUP].isin(multiposition[multiposition.gt(1)].index)
    for name in MODEL_NAMES:
        print(f"Searching {name}: grouped macro F1; test data excluded...", flush=True)
        search = make_search(templates[name], name, cv, cfg)
        with threadpool_limits(limits=1):
            search.fit(x_train, y_train)
        search_table(search).to_csv(reports / f"search_{name}.csv", index=False)
        raw = search.best_estimator_
        print(f"Checking grouped calibration for {name}...", flush=True)
        method, summary, fold_scores, reliability, importance, calibration_audit = (
            compare_calibration(raw, train, cv, cfg)
        )
        selection_rows.append(summary.assign(model=name))
        folds_rows.append(fold_scores.assign(model=name))
        reliability.assign(model=name).to_csv(
            reports / f"selection_reliability_{name}.csv", index=False
        )
        write_json(reports / f"calibration_splits_{name}.json", calibration_audit)
        if not importance.empty:
            importance.to_csv(reports / "permutation_importance_folds.csv", index=False)
            importance.groupby("feature").macro_f1_decrease.agg(
                ["mean", "std", "count"]
            ).reset_index().to_csv(reports / "permutation_importance.csv", index=False)
        with threadpool_limits(limits=1):
            baseline = clone(templates[name]).fit(x_train, y_train)
            calibration_cv = grouped_folds(train, cfg["calibration_folds"], cfg["random_state"])
            sigmoid = calibrated(raw, calibration_cv).fit(x_train, y_train)
        predictor = raw if method == "raw" else sigmoid
        selected[name] = {
            "parameters": search.best_params_,
            "cv_macro_f1": float(search.best_score_),
            "probability_method": method,
            "cv_log_loss": float(summary.set_index("method").loc[method, "log_loss"]),
        }
        fitted[name] = raw
        joblib.dump(
            {"pipeline": raw, "predictor": predictor, "probability_method": method},
            models / f"{name}.joblib",
            compress=3,
        )
        # No model/parameter choice below this point depends on the held-out results.
        for variant, model in [
            ("baseline", baseline),
            ("tuned_raw", raw),
            ("tuned_sigmoid", sigmoid),
        ]:
            prediction = model.predict(x_test)
            probabilities = model.predict_proba(x_test)
            metrics, per_class, matrix = calculate_metrics(y_test, prediction, classes)
            probability_scores, curve = probability_metrics(
                y_test, probabilities, model.classes_, cfg["reliability_bins"]
            )
            all_metrics.append(
                {
                    "model": name,
                    "variant": variant,
                    "partition": "test",
                    "support": len(test),
                    "app_selected": variant == f"tuned_{method}",
                    **metrics,
                    **probability_scores,
                }
            )
            all_per_class.append(per_class.assign(model=name, variant=variant))
            curves.append(curve.assign(model=name, variant=variant))
            pd.DataFrame(matrix, index=pd.Index(classes, name="observed"), columns=classes).to_csv(
                reports / f"confusion_{name}_{variant}.csv"
            )
            pd.DataFrame(
                probabilities, columns=["probability_" + c for c in model.classes_]
            ).assign(
                observation_id=test.observation_id,
                observed=y_test,
                predicted=prediction,
            ).to_csv(models / f"test_predictions_{name}_{variant}.csv", index=False)
        if multi_test.any():
            scores, _, _ = calculate_metrics(
                y_test[multi_test], predictor.predict(x_test[multi_test]), classes
            )
            multi_rows.append(
                {
                    "model": name,
                    "test_rows": int(multi_test.sum()),
                    "test_players": test.loc[multi_test, GROUP].nunique(),
                    **scores,
                }
            )
    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(reports / "test_metrics.csv", index=False)
    pd.concat(all_per_class).to_csv(reports / "per_class_metrics.csv", index=False)
    pd.concat(curves).to_csv(reports / "test_reliability.csv", index=False)
    pd.concat(selection_rows).to_csv(reports / "calibration_selection.csv", index=False)
    pd.concat(folds_rows).to_csv(reports / "calibration_selection_folds.csv", index=False)
    feature_effects(fitted).to_csv(reports / "feature_effects.csv", index=False)
    pd.DataFrame(multi_rows, columns=["model", "test_rows", "test_players"] + METRICS).to_csv(
        reports / "multiposition_classification.csv", index=False
    )
    write_json(
        reports / "multiposition_audit.json",
        {
            "players_with_multiple_eligible_match_roles": int(multiposition.gt(1).sum()),
            "eligible_players": len(multiposition),
            "heldout_rows": int(multi_test.sum()),
            "interpretation": "Descriptive exposure and same-match classification only; no adaptation-success outcome, counterfactual or temporal validation.",
        },
    )
    best = max(selected, key=lambda name: selected[name]["cv_macro_f1"])
    write_json(
        reports / "selection.json",
        {
            "models": selected,
            "default_model": best,
            "algorithm_selection": "highest grouped training CV macro F1 of tuned raw pipelines",
            "probability_selection": "lowest pooled training OOF log loss, raw vs nested-group sigmoid; ties prefer raw",
            "diagnostic_limit": "Hyperparameter selection reused training folds; selection scores are not independent performance estimates.",
        },
    )
    configuration = {
        "task": "Same-match observed-position classification, not validated positional adaptation",
        "settings": cfg,
        "baseline_settings": baseline_cfg,
        "features": FEATURES,
        "classes": classes,
        "input_sha256": hashes,
        "python": platform.python_version(),
        "code_sha256": {
            p.relative_to(root).as_posix(): sha256(p) for p in sorted((root / "src").rglob("*.py"))
        },
        "inputs_unchanged": all(sha256(root / p) == digest for p, digest in hashes.items()),
        "seconds": time.monotonic() - started,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "streamlit", "plotly"]
        },
    }
    if not configuration["inputs_unchanged"]:
        raise ValueError("Upstream inputs changed during training")
    write_json(reports / "configuration.json", configuration)
    files = list(models.iterdir()) + [
        p
        for p in reports.iterdir()
        if p.suffix in {".csv", ".json"}
        and p.name not in {"artifact_manifest.json", "execution_checks.json"}
    ]
    write_json(
        manifest_path,
        {
            "schema_version": 1,
            "features": FEATURES,
            "classes": classes,
            "packages": {
                p: configuration["packages"][p]
                for p in ["scikit-learn", "numpy", "pandas", "scipy", "joblib"]
            },
            "files": {p.relative_to(outputs).as_posix(): sha256(p) for p in sorted(files)},
        },
    )
    print(metrics.to_string(index=False), flush=True)
    print(f"Finished in {configuration['seconds']:.1f}s; dashboard artifacts: {models}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, help="Isolated directory for reproducibility checks"
    )
    args = parser.parse_args()
    run(output_root=args.output_root)


if __name__ == "__main__":
    main()
