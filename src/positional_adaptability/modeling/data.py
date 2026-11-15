"""Explicit predictor selection and auditable eligibility over Week 8 features."""

import numpy as np
import pandas as pd

from positional_adaptability.features.aggregate import KEY, summarize_position
from positional_adaptability.features.per90_features import (
    CANDIDATE_COUNTS,
    MINUTES_BASES,
    unique_appearances,
)
from positional_adaptability.processing.positions import taxonomy
from positional_adaptability.validation.checks import research_guard

TARGET = "normalized_position"
GROUP = "canonical_player_id"
# Reuse reviewed Week 8 rates. Spatial summaries are reviewed in features/events.py;
# they describe recorded event locations, never provider position IDs or tracking.
FEATURES = [c + "_per90" for c in CANDIDATE_COUNTS] + [
    "xg_per90",
    "carry_distance_per90",
    "pass_completion_pct",
    "average_x",
    "average_y",
    "x_std",
    "y_std",
]
SPATIAL = {"average_x", "average_y", "x_std", "y_std"}


def select_features(frame, features=None):
    """An allowlist rejects even numeric labels/IDs; missing cells stay missing."""
    features = FEATURES if features is None else list(features)
    if not features or len(set(features)) != len(features) or set(features) - set(FEATURES):
        raise ValueError("Predictors must be a nonempty unique subset of the reviewed allowlist")
    missing = set(features) - set(frame)
    if missing:
        raise ValueError(f"Missing required predictors: {sorted(missing)}")
    values = frame[features].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(values.to_numpy()).any() or values.lt(0).any().any():
        raise ValueError("Nonfinite or negative predictor; rerun upstream cleaning")
    bounded = [f for f in features if f in SPATIAL | {"pass_completion_pct"}]
    if values[bounded].gt(100).any().any():
        raise ValueError("Normalized location/percentage outside reviewed bounds")
    return values


def build_dataset(frame, cfg, minimum_class_players=10):
    required = set(
        KEY
        + FEATURES
        + [
            GROUP,
            TARGET,
            "is_generated",
            "source_file",
            "source_record_id",
            "minutes_played",
            "minutes_basis",
            "dominant_position_share",
            "position_basis",
            "identity_in_registry",
            "eligible_for_model",
            "eligible_for_positional_analysis",
            "performance_coverage",
            "event_match_audited",
            "recorded_player_events",
        ]
    )
    if missing := required - set(frame):
        raise ValueError(f"Missing required training inputs: {sorted(missing)}")
    research_guard(frame)
    clean = unique_appearances(frame).sort_values(KEY).reset_index(drop=True)
    expected_identity = clean.source + ":" + clean.player_id
    if clean[GROUP].isna().any() or not clean[GROUP].eq(expected_identity).all():
        raise ValueError("Source/player identity mismatch")
    allowed = taxonomy()[0]["classes"] + ["UNKNOWN"]
    if not clean[TARGET].isin(allowed).all():
        raise ValueError("Unrecognized position label")
    # Each rule is recorded independently; failure counts can overlap.
    rules = {
        "reviewed_source": clean.source.eq("statsbomb"),
        "observed_position": clean.position_basis.eq("observed_match_interval"),
        "known_outfield_position": clean[TARGET].isin(set(allowed) - {"GK", "UNKNOWN"}),
        "sufficient_minutes": clean.minutes_played.ge(cfg["minimum_minutes"]),
        "reviewed_minutes": clean.minutes_basis.eq(MINUTES_BASES["statsbomb"]),
        "dominant_position": clean.dominant_position_share.between(
            cfg["minimum_dominant_position_share"], 1
        ),
        "registered_identity": clean.identity_in_registry.eq(True),
        "upstream_eligible": clean.eligible_for_model.eq(True),
        "week8_eligible": clean.eligible_for_positional_analysis.eq(True),
        "audited_event_sample": clean.event_match_audited.eq(True)
        & clean.recorded_player_events.gt(0)
        & clean.performance_coverage.eq("observed_provider_event_sample"),
    }
    valid = pd.DataFrame(rules).fillna(False)
    keep = valid.all(axis=1)
    audit = clean[KEY + [GROUP, TARGET]].copy()
    audit["included"] = keep
    audit["exclusion_reasons"] = [
        ";".join(valid.columns[~row]) for row in valid.to_numpy(dtype=bool)
    ]
    cohort = clean.loc[keep].reset_index(drop=True)
    if cohort.empty:
        raise ValueError("No eligible observed-position training observations")
    select_features(cohort)
    counts = cohort.groupby(TARGET)[GROUP].nunique()
    if len(counts) < 2 or counts.lt(minimum_class_players).any():
        raise ValueError(
            f"Insufficient distinct players per class; review taxonomy explicitly: {counts.to_dict()}"
        )
    quality = {
        "input_rows": len(frame),
        "deduplicated_rows": len(clean),
        "exact_duplicates_removed": len(frame) - len(clean),
        "input_players_by_source": clean.groupby("source")[GROUP].nunique().to_dict(),
        "input_rows_by_source": clean.groupby("source").size().to_dict(),
        "eligible_rows": len(cohort),
        "eligible_players": cohort[GROUP].nunique(),
        "excluded_rows": int((~keep).sum()),
        "failed_rules_overlapping": (~valid).sum().to_dict(),
        "class_rows": cohort[TARGET].value_counts().sort_index().to_dict(),
        "class_players_nonadditive": counts.to_dict(),
        "majority_minority_row_ratio": float(
            cohort[TARGET].value_counts().max() / cohort[TARGET].value_counts().min()
        ),
        "selected_feature_count": len(FEATURES),
        "missing_cells": int(cohort[FEATURES].isna().sum().sum()),
        "rows_with_missing_features": int(cohort[FEATURES].isna().any(axis=1).sum()),
        "class_decision": "Retain all observed eligible outfield classes; no label merging or inferred alternatives.",
    }
    return cohort, audit, quality


def verify_observed_labels(cohort, intervals):
    """Cross-check eligible labels, shares and minutes against stored intervals."""
    rows = []
    for key, group in intervals[intervals.source.eq("statsbomb")].groupby(KEY):
        if not group.position_basis.eq("observed_match_interval").all():
            raise ValueError("Unverified positional interval basis")
        label, share = summarize_position(group)
        rows.append(
            dict(zip(KEY, key))
            | {
                "interval_label": label,
                "interval_share": share,
                "interval_minutes": group.minutes_played.sum(min_count=len(group)),
            }
        )
    checked = cohort.merge(pd.DataFrame(rows), on=KEY, how="left", validate="one_to_one")
    if not (
        checked[TARGET].eq(checked.interval_label).all()
        and np.allclose(checked.dominant_position_share, checked.interval_share)
        and np.allclose(checked.minutes_played, checked.interval_minutes)
    ):
        raise ValueError("Training labels/exposure disagree with observed position intervals")


def feature_inventory(frame, cohort, train, test):
    """Describe every input field; test coverage is audited, never used for selection."""
    rows = []
    for name in frame.columns:
        selected = name in FEATURES
        reason = "Excluded: metadata, leakage risk, unsupported or redundant measurement"
        unit = "not a predictor"
        if name == TARGET:
            reason = "Target only: observed dominant match position"
        elif name == GROUP or name in KEY:
            reason = "Identity/split audit only"
        elif selected:
            unit = "events per observed 90 minutes"
            reason = "Reviewed Week 8 rate; same-match observed performance"
            if name in SPATIAL:
                unit = "normalized 0-100 pitch-coordinate units"
                reason = "Recorded-event location mean/spread; no off-ball or position-label data"
            elif name == "pass_completion_pct":
                unit = "percent completed/attempted passes"
            elif name == "xg_per90":
                unit = "provider expected goals per 90 minutes"
            elif name == "carry_distance_per90":
                unit = "normalized-coordinate distance per 90 minutes; not metres"
        row = {"feature": name, "selected": selected, "reason": reason, "unit": unit}
        for split, part in [("cohort", cohort), ("train", train), ("test", test)]:
            row[f"{split}_rows"] = len(part)
            row[f"{split}_missing"] = int(part[name].isna().sum())
        if selected:
            row["train_unique_observed_values"] = train[name].nunique()
            row["train_all_missing_dropped"] = bool(train[name].isna().all())
        rows.append(row)
    return pd.DataFrame(rows)
