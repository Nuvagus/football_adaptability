"""Probability integrity and calibration diagnostics (not adaptation outcomes)."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def validate_probabilities(probabilities, classes):
    p = np.asarray(probabilities, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != len(classes)
        or not len(p)
        or len(set(classes)) != len(classes)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-8)
    ):
        raise ValueError("Invalid class probabilities")
    return p


def probability_metrics(y, probabilities, classes, bins=8):
    """Multiclass Brier=sum across classes; ECE uses top-class confidence.

    Classwise reliability bins are exported too. Empty bins are omitted, never
    shown as measured zero. These estimates have sampling uncertainty.
    """
    classes = np.asarray(classes)
    p = validate_probabilities(probabilities, classes)
    y = np.asarray(y)
    if len(y) != len(p) or not set(y) <= set(classes):
        raise ValueError("Probability labels do not match observations")
    actual = (y[:, None] == classes[None, :]).astype(float)
    rows = []
    confidence = p.max(axis=1)
    correct = classes[p.argmax(axis=1)] == y
    for label, values, outcome in [("top_label", confidence, correct)] + [
        (label, p[:, i], actual[:, i]) for i, label in enumerate(classes)
    ]:
        assignments = np.minimum((values * bins).astype(int), bins - 1)
        for b in range(bins):
            mask = assignments == b
            if mask.any():
                rows.append(
                    {
                        "class": label,
                        "bin": b,
                        "count": int(mask.sum()),
                        "mean_probability": float(values[mask].mean()),
                        "observed_fraction": float(outcome[mask].mean()),
                    }
                )
    table = pd.DataFrame(rows)
    top = table[table["class"].eq("top_label")]
    metrics = {
        "log_loss": float(log_loss(y, p, labels=classes)),
        "multiclass_brier": float(np.mean(np.sum((p - actual) ** 2, axis=1))),
        "top_label_ece": float(
            ((top.mean_probability - top.observed_fraction).abs() * top["count"]).sum() / len(y)
        ),
    }
    return metrics, table
