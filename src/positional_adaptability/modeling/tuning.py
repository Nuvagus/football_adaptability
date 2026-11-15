"""Bounded searches and player-disjoint probability calibration, offline only."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from threadpoolctl import threadpool_limits

from positional_adaptability.modeling.data import TARGET, select_features
from positional_adaptability.modeling.evaluation import calculate_metrics
from positional_adaptability.modeling.probability import probability_metrics
from positional_adaptability.modeling.splits import grouped_folds


def make_search(template, name, folds, cfg):
    common = dict(
        scoring="f1_macro",
        cv=folds,
        refit=True,
        n_jobs=cfg["n_jobs"],
        error_score="raise",
        return_train_score=False,
    )
    if name == "logistic_regression":
        return GridSearchCV(template, cfg[name], **common)
    return RandomizedSearchCV(
        template,
        cfg[name],
        n_iter=cfg["forest_candidates"],
        random_state=cfg["random_state"],
        **common,
    )


def calibrated(template, folds):
    # Explicit indices preserve player grouping; integer cv would lose it.
    # ensemble=False retains a single full-training base pipeline for explanation.
    return CalibratedClassifierCV(
        clone(template), method="sigmoid", cv=folds, ensemble=False, n_jobs=1
    )


def compare_calibration(template, train, folds, cfg):
    """Choose raw vs sigmoid by grouped out-of-fold log loss, never test results.

    Hyperparameters have already been selected on this training cohort. These
    selection diagnostics are therefore not nested estimates of generalization.
    Each sigmoid fit nevertheless excludes the outer validation players, and its
    calibration inputs are themselves generated using inner grouped folds.
    """
    x, y = select_features(train), train[TARGET]
    classes = np.sort(y.unique())
    outputs = {method: np.zeros((len(train), len(classes))) for method in ["raw", "sigmoid"]}
    fold_metrics, importance, audits = [], [], []
    for fold, (fit, valid) in enumerate(folds):
        fitting = train.iloc[fit].reset_index(drop=True)
        inner = grouped_folds(fitting, cfg["calibration_folds"], cfg["random_state"])
        audits.append(
            {
                "outer_fold": fold,
                "inner_folds": len(inner),
                "player_overlap": 0,
                "fit_rows": len(fit),
                "validation_rows": len(valid),
            }
        )
        for method in outputs:
            model = clone(template) if method == "raw" else calibrated(template, inner)
            with threadpool_limits(limits=1):
                model.fit(x.iloc[fit], y.iloc[fit])
            if not np.array_equal(model.classes_, classes):
                raise ValueError("Calibration class order mismatch")
            probs = model.predict_proba(x.iloc[valid])
            outputs[method][valid] = probs
            scores, _ = probability_metrics(y.iloc[valid], probs, classes, cfg["reliability_bins"])
            scores.update(
                calculate_metrics(y.iloc[valid], model.predict(x.iloc[valid]), classes)[0]
            )
            fold_metrics.append({"method": method, "fold": fold, **scores})
            if method == "raw" and hasattr(model.named_steps["classifier"], "feature_importances_"):
                effects = permutation_importance(
                    model,
                    x.iloc[valid],
                    y.iloc[valid],
                    scoring="f1_macro",
                    n_repeats=cfg["permutation_repeats"],
                    random_state=cfg["random_state"],
                    n_jobs=1,
                )
                for feature, values in zip(x.columns, effects.importances):
                    for repeat, value in enumerate(values):
                        importance.append(
                            {
                                "fold": fold,
                                "repeat": repeat,
                                "feature": feature,
                                "macro_f1_decrease": float(value),
                            }
                        )
    summary, curves = [], []
    for method, probs in outputs.items():
        scores, curve = probability_metrics(y, probs, classes, cfg["reliability_bins"])
        summary.append({"method": method, **scores})
        curves.append(curve.assign(method=method))
    summary = pd.DataFrame(summary)
    # Stable preference for raw in a tie; no complexity added without improvement.
    selected = summary.sort_values("log_loss", kind="stable").iloc[0].method
    return (
        selected,
        summary,
        pd.DataFrame(fold_metrics),
        pd.concat(curves),
        pd.DataFrame(importance),
        audits,
    )


def search_table(search):
    results = pd.DataFrame(search.cv_results_)
    columns = [c for c in results if c.startswith("split") and c.endswith("test_score")]
    columns += ["mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
    table = results[columns].copy()
    table["parameters"] = results.params.map(lambda value: json.dumps(value, sort_keys=True))
    return table
