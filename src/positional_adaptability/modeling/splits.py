"""Deterministic player-group holdout and validation folds, with explicit checks."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from positional_adaptability.modeling.data import GROUP, TARGET


def validate_partition(frame, left, right):
    left, right = np.asarray(left), np.asarray(right)
    if not len(left) or not len(right):
        raise ValueError("Empty training or evaluation partition")
    if len(np.unique(np.concatenate([left, right]))) != len(frame) or len(left) + len(right) != len(
        frame
    ):
        raise ValueError("Partition must cover each observation exactly once")
    a, b = frame.iloc[left], frame.iloc[right]
    if set(a[GROUP]) & set(b[GROUP]):
        raise ValueError("Player leakage across partitions")
    classes = set(frame[TARGET])
    if set(a[TARGET]) != classes or set(b[TARGET]) != classes:
        raise ValueError(
            "A split lacks a class; review sample size or fold configuration explicitly"
        )


def grouped_folds(frame, n_splits, seed):
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("At least two grouped folds are required")
    counts = frame.groupby(TARGET)[GROUP].nunique()
    if counts.min() < n_splits:
        raise ValueError("Insufficient distinct players per class for requested grouped folds")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(frame, frame[TARGET], groups=frame[GROUP]))
    for train, valid in folds:
        validate_partition(frame, train, valid)
    return folds


def make_splits(cohort, cfg):
    # Always fold zero: never search random seeds/folds for a better test score.
    train, test = grouped_folds(cohort, cfg["holdout_folds"], cfg["random_state"])[0]
    training = cohort.iloc[train].reset_index(drop=True)
    cv = grouped_folds(training, cfg["cv_folds"], cfg["random_state"])
    manifest = cohort[["source", "match_id", "player_id", GROUP, TARGET]].copy()
    manifest["partition"] = "test"
    manifest.loc[train, "partition"] = "train"
    manifest["cv_validation_fold"] = pd.Series(pd.NA, index=manifest.index, dtype="Int64")
    for fold, (_, valid) in enumerate(cv):
        manifest.loc[train[valid], "cv_validation_fold"] = fold
    audit = {
        "method": "StratifiedGroupKFold; fixed first outer fold as holdout",
        "group": GROUP,
        "random_state": cfg["random_state"],
        "train_rows": len(train),
        "test_rows": len(test),
        "train_players": training[GROUP].nunique(),
        "test_players": cohort.iloc[test][GROUP].nunique(),
        "test_fraction_rows": len(test) / len(cohort),
        "player_overlap": 0,
        "shared_matches": len(set(training.match_id) & set(cohort.iloc[test].match_id)),
        "cv_folds": len(cv),
        "cv_player_overlap": [0 for _ in cv],
        "all_classes_in_each_partition": True,
    }
    return train, test, cv, manifest, audit
