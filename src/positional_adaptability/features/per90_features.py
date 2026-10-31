"""Week 8 coverage guards around the existing Week 6 rate and season functions.

No source records are created here. A recorded event zero is usable only in an
audited provider match with attributable player events. That is evidence about
the supplied event sample, never proof of complete real-world performance.
"""

import numpy as np
import pandas as pd

from positional_adaptability.features.aggregate import KEY
from positional_adaptability.features.events import feature_availability
from positional_adaptability.processing.positions import taxonomy
from positional_adaptability.processing.preprocessing import TOTALS, derive_rates

MINUTES_BASES = {
    "statsbomb": "chronological_events_observed_period_ends",
    "wyscout": "unavailable_exact_period_ends",
    "transfermarkt": "provider_reported_appearance_minutes_not_position_minutes",
}
POSITION_LABELS = {
    "GK": "GK",
    "CB": "CB",
    "FB_WB": "FB/WB",
    "DM": "DM",
    "CM": "CM",
    "AM": "AM",
    "WINGER": "W",
    "FORWARD": "ST",
    "UNKNOWN": "Unknown",
}
# Inherited aerial_duels means aerial losses; defensive_duels duplicates tackles.
# Located-event counts can undercount events lacking coordinates. Keep these
# legacy fields for traceability, but do not recommend them for comparisons.
EXCLUDED_PREDICTORS = {
    "aerial_duels",
    "defensive_duels",
    "events_in_final_third",
    "events_in_penalty_area",
}
CANDIDATE_COUNTS = [c for c in TOTALS if c not in EXCLUDED_PREDICTORS | {"xg", "carry_distance"}]
PROFILE_METRICS = [
    "shots_per90",
    "completed_passes_per90",
    "key_passes_per90",
    "successful_dribbles_per90",
    "tackles_per90",
    "interceptions_per90",
    "clearances_per90",
    "ball_recoveries_per90",
    "pressures_per90",
    "carries_per90",
]
METRIC_LABELS = {
    "shots_per90": "Shots",
    "completed_passes_per90": "Completed passes",
    "key_passes_per90": "Key passes",
    "successful_dribbles_per90": "Successful dribbles",
    "tackles_per90": "Tackles",
    "interceptions_per90": "Interceptions",
    "clearances_per90": "Clearances",
    "ball_recoveries_per90": "Ball recoveries",
    "pressures_per90": "Pressures",
    "carries_per90": "Carries",
}


def unique_appearances(frame):
    """Drop identical copies; reject conflicting source/player/match records."""
    clean = frame.drop_duplicates().copy()
    if clean[KEY].isna().any().any() or clean.duplicated(KEY).any():
        raise ValueError("Missing or conflicting player-match keys")
    return clean.reset_index(drop=True)


def event_coverage(events, source):
    """Audit IDs, match periods and attributable non-shootout events."""
    if not events.source.eq(source).all():
        raise ValueError("Mixed providers in event coverage input")
    e = events.drop_duplicates().copy()
    event_key = ["source", "match_id", "raw_event_id"]
    if e[event_key].isna().any().any() or e.duplicated(event_key).any():
        raise ValueError("Missing or conflicting event IDs")
    e = e[e.period.between(1, 4)]
    match_rows = []
    for (provider, match), group in e.groupby(["source", "match_id"]):
        periods = set(group.period)
        complete = {1, 2}.issubset(periods)
        if source == "statsbomb":
            ends = set(group.loc[group.event_type.eq("Half End"), "period"])
            complete &= periods.issubset(ends)
        match_rows.append({"source": provider, "match_id": match, "event_match_audited": complete})
    if not match_rows:
        raise ValueError(f"No non-shootout matches in {source} event input")
    counts = e.dropna(subset=["player_id"]).groupby(KEY).size().rename("recorded_player_events")
    return counts.reset_index(), pd.DataFrame(match_rows)


def prepare_per90(frame, cfg, coverage=None):
    """Retain appearances; invalidate unsupported rates before recalculating.

    Unknown playing-time conventions fail closed. Invalid measurements belong
    in upstream cleaning, not in silently corrected Week 8 research outputs.
    """
    out = unique_appearances(frame)
    if not out.source.isin(MINUTES_BASES).all():
        raise ValueError("Unreviewed provider")
    if not out.is_generated.eq(False).all():
        raise ValueError("Generated or unidentified observations are forbidden")
    if not out.canonical_player_id.eq(out.source + ":" + out.player_id).all():
        raise ValueError("Source/player identity mismatch")
    if not out.normalized_position.isin(taxonomy()[0]["classes"] + ["UNKNOWN"]).all():
        raise ValueError("Unknown position taxonomy label")
    if not out.minutes_basis.eq(out.source.map(MINUTES_BASES)).all():
        raise ValueError("Unreviewed playing-time basis")
    numeric = out[TOTALS + ["minutes_played"]]
    if ((numeric.notna() & ~np.isfinite(numeric)) | numeric.lt(0)).any().any():
        raise ValueError("Invalid measurements; rerun upstream cleaning")
    if out.loc[out.source.eq("wyscout"), "minutes_played"].notna().any():
        raise ValueError("Wyscout exact minutes require independent validation")
    if out.minutes_played.gt(out.match_duration_minutes + 0.05).any():
        raise ValueError("Playing time exceeds observed match duration")
    out["recorded_player_events"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["event_match_audited"] = False
    out["performance_coverage"] = "provider_reported_appearance_statistics"
    for source in sorted(set(out.source) - {"transfermarkt"}):
        if coverage is None or source not in coverage:
            raise ValueError(f"Event coverage audit required for {source}")
        counts, matches = coverage[source]
        mask = out.source.eq(source)
        observed = out.loc[mask, KEY].merge(counts, on=KEY, how="left", validate="one_to_one")
        observed = observed.merge(
            matches, on=["source", "match_id"], how="left", validate="many_to_one"
        )
        # A count of recorded events can be zero without claiming zero performance.
        n = observed.recorded_player_events.fillna(0).astype(int).to_numpy()
        audited = observed.event_match_audited.eq(True).to_numpy()
        out.loc[mask, "recorded_player_events"] = n
        out.loc[mask, "event_match_audited"] = audited
        status = np.where(
            ~audited,
            "match_event_coverage_unverified",
            np.where(n == 0, "no_attributable_player_events", "observed_provider_event_sample"),
        )
        out.loc[mask, "performance_coverage"] = status
        unavailable = mask & out.performance_coverage.ne("observed_provider_event_sample")
        out.loc[unavailable, TOTALS] = np.nan
        for metric, available in feature_availability(source).items():
            if metric in TOTALS and not available:
                out.loc[mask, metric] = np.nan
    tm = out.source.eq("transfermarkt")
    out.loc[tm, [m for m in TOTALS if m not in {"goals", "assists"}]] = np.nan
    out = derive_rates(out)
    out["position_category"] = out.normalized_position.map(POSITION_LABELS)
    out["per90_available"] = out[[m + "_per90" for m in TOTALS]].notna().any(axis=1)
    out["per90_status"] = np.select(
        [out.minutes_played.isna(), out.minutes_played.eq(0), ~out.per90_available],
        ["minutes_missing", "zero_minutes", "performance_unavailable"],
        default="available",
    )
    out["short_appearance"] = out.minutes_played.gt(0) & out.minutes_played.lt(
        cfg["minimum_minutes"]
    )
    out["eligible_for_positional_analysis"] = (
        out.eligible_for_model.eq(True)
        & out.source.eq("statsbomb")
        & out.per90_available
        & out.minutes_played.ge(cfg["minimum_minutes"])
        & out.dominant_position_share.ge(cfg["minimum_dominant_position_share"])
        & out.position_basis.eq("observed_match_interval")
        & ~out.normalized_position.isin(["GK", "UNKNOWN"])
        & out.identity_in_registry.eq(True)
    )
    return out


def quality_table(frame, dataset, cohort):
    rows = []
    for source, group in frame.groupby("source", sort=True):
        for metric in [m + "_per90" for m in TOTALS] + ["pass_completion_pct"]:
            s = group[metric]
            rows.append(
                {
                    "metric": metric,
                    "source_dataset": dataset,
                    "source": source,
                    "cohort": cohort,
                    "total_observations": len(group),
                    "valid_observations": int(s.notna().sum()),
                    "missing_percent": 100 * s.isna().mean(),
                    "median": s.median() if s.notna().any() else np.nan,
                    "minimum": s.min(),
                    "maximum": s.max(),
                }
            )
    return pd.DataFrame(rows)


def flag_outliers(frame, min_reference=20):
    """Upper Tukey outer fences (Q3 + 3 IQR), within provider/position.

    Fit only to eligible appearances; inspect all measured appearances in that
    provider/position. Zero-IQR metrics and small groups have no fitted fence.
    These are review flags, not deletion rules or fitted ML transformations.
    """
    rows, fences = [], []
    reference = frame[frame.eligible_for_positional_analysis]
    for (source, position), group in reference.groupby(["source", "normalized_position"]):
        target = frame[frame.source.eq(source) & frame.normalized_position.eq(position)]
        for metric in PROFILE_METRICS:
            values = group[metric].dropna()
            q1, q3 = values.quantile([0.25, 0.75]) if len(values) else (np.nan, np.nan)
            usable = len(values) >= min_reference and q3 > q1
            fence = q3 + 3 * (q3 - q1) if usable else np.nan
            fences.append(
                {
                    "source": source,
                    "normalized_position": position,
                    "metric": metric,
                    "reference_observations": len(values),
                    "upper_fence": fence,
                    "status": "fitted" if usable else "insufficient_sample_or_zero_iqr",
                }
            )
            for row in target[target[metric].gt(fence)].itertuples():
                rows.append(
                    {
                        **{k: getattr(row, k) for k in KEY},
                        "normalized_position": position,
                        "metric": metric,
                        "value": getattr(row, metric),
                        "upper_fence": fence,
                        "minutes_played": row.minutes_played,
                        "eligible_for_positional_analysis": row.eligible_for_positional_analysis,
                    }
                )
    columns = KEY + [
        "normalized_position",
        "metric",
        "value",
        "upper_fence",
        "minutes_played",
        "eligible_for_positional_analysis",
    ]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(fences)
