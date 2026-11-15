"""Held-out and grouped-CV metrics, plus fitted-model descriptive importance."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

METRICS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"]


def calculate_metrics(y_true, y_pred, classes):
    if not len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Metrics require equal nonempty observed/predicted arrays")
    if (
        len(set(classes)) != len(classes)
        or not set(y_true) <= set(classes)
        or not set(y_pred) <= set(classes)
    ):
        raise ValueError("Unknown or duplicate metric classes")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "class": classes,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }
    return metrics, per_class, confusion_matrix(y_true, y_pred, labels=classes)


def evaluate_models(models, x_train, y_train, x_test, y_test, folds, classes):
    fitted, results, per_class, matrices, cv_rows, predictions = {}, [], [], {}, [], {}
    for name, template in models.items():
        print(
            f"Training {name}: {len(folds)} grouped validation folds and training partition...",
            flush=True,
        )
        for fold, (fit, valid) in enumerate(folds):
            model = clone(template).fit(x_train.iloc[fit], y_train.iloc[fit])
            metrics, _, _ = calculate_metrics(
                y_train.iloc[valid], model.predict(x_train.iloc[valid]), classes
            )
            cv_rows.append({"model": name, "fold": fold, "validation_rows": len(valid), **metrics})
        model = clone(template).fit(x_train, y_train)
        prediction = model.predict(x_test)
        metrics, report, matrix = calculate_metrics(y_test, prediction, classes)
        fitted[name] = model
        results.append({"model": name, "partition": "test", "support": len(y_test), **metrics})
        per_class.append(report.assign(model=name))
        matrices[name] = matrix
        probabilities = model.predict_proba(x_test)
        predictions[name] = pd.DataFrame(
            probabilities, columns=["probability_" + c for c in model.classes_]
        ).assign(predicted_position=prediction, observed_position=np.asarray(y_test))
    return {
        "fitted": fitted,
        "metrics": pd.DataFrame(results),
        "per_class": pd.concat(per_class, ignore_index=True),
        "confusion": matrices,
        "cv": pd.DataFrame(cv_rows),
        "predictions": predictions,
    }


def feature_effects(fitted):
    rows = []
    for name, pipeline in fitted.items():
        features = pipeline.named_steps["imputer"].get_feature_names_out()
        estimator = pipeline.named_steps["classifier"]
        if name == "random_forest":
            rows.extend(
                {
                    "model": name,
                    "class": "all",
                    "feature": f,
                    "kind": "training_mean_decrease_impurity",
                    "value": float(v),
                }
                for f, v in zip(features, estimator.feature_importances_)
            )
        elif name == "logistic_regression":
            labels = estimator.classes_ if len(estimator.classes_) > 2 else estimator.classes_[1:]
            for label, coefficients in zip(labels, estimator.coef_):
                rows.extend(
                    {
                        "model": name,
                        "class": label,
                        "feature": f,
                        "kind": "coefficient_per_training_standard_deviation",
                        "value": float(v),
                    }
                    for f, v in zip(features, coefficients)
                )
    return pd.DataFrame(rows)
