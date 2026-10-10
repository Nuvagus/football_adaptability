"""Player-match and interval-aware player-position aggregation, without identity joins."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa

from positional_adaptability.core import VERSION, load_config
from positional_adaptability.features.events import CONTINUOUS, COUNTS, compute
from positional_adaptability.processing.minutes import per90
from positional_adaptability.processing.positions import taxonomy

KEY = ["source", "match_id", "player_id"]


def concat_normalized(frames):
    """Promote genuinely absent fields to nullable columns without inventing rows."""
    tables = [pa.Table.from_pandas(frame, preserve_index=False) for frame in frames]
    return pa.concat_tables(tables, promote_options="permissive").to_pandas()


def lineage(frame):
    def flatten(values):
        result = set()
        for value in values:
            if isinstance(value, str) and value.startswith("["):
                result.update(flatten(json.loads(value)))
            else:
                result.add(str(value))
        return result

    return {
        "source_file": json.dumps(sorted(flatten(frame.source_file))),
        "source_record_id": json.dumps(sorted(flatten(frame.source_record_id))),
        "ingestion_timestamp": frame.ingestion_timestamp.max(),
        "transformation_version": VERSION,
    }


def summarize_position(frame):
    totals = frame.groupby("normalized_position").minutes_played.sum(min_count=1).dropna()
    if totals.empty or totals.max() <= 0:
        return "UNKNOWN", np.nan
    top = totals[totals.eq(totals.max())]
    return (top.index[0] if len(top) == 1 else "UNKNOWN"), totals.max() / totals.sum()


def build_source(store, source):
    cfg = load_config("pipeline", store.root)
    base = store.root / "data/processed" / source
    positions = pd.read_parquet(base / "player_match_positions.parquet")
    events = pd.read_parquet(base / "events_normalized.parquet")
    event_groups = {key: frame for key, frame in events.dropna(subset=["player_id"]).groupby(KEY)}
    rows, position_rows = [], []
    for key, group in positions.groupby(KEY):
        e = event_groups.get(key, events.iloc[:0])
        first = group.iloc[0]
        label, share = summarize_position(group)
        minutes = group.minutes_played.sum(min_count=len(group))
        row = {
            k: first[k]
            for k in KEY
            + [
                "competition_id",
                "competition",
                "season_id",
                "season",
                "match_date",
                "team_id",
                "team",
                "opponent",
                "player_name",
                "position_basis",
                "minutes_basis",
                "match_duration_minutes",
            ]
        }
        row.update(
            lineage(
                pd.concat(
                    [
                        group[["source_file", "source_record_id", "ingestion_timestamp"]],
                        e[["source_file", "source_record_id", "ingestion_timestamp"]],
                    ],
                    ignore_index=True,
                )
            )
        )
        row.update(
            normalized_position=label,
            position_group=taxonomy()[0]["groups"][label],
            source_position=json.dumps(sorted(group.source_position.dropna().unique().tolist())),
            minutes_played=minutes,
            started=bool(group.started.any()),
            dominant_position_share=share,
            positions_observed=json.dumps(sorted(group.normalized_position.unique().tolist()))
            if first["position_basis"] == "observed_match_interval"
            else "[]",
            observed_match_positions=int(
                group.normalized_position[group.normalized_position.ne("UNKNOWN")].nunique()
            )
            if first["position_basis"] == "observed_match_interval"
            else 0,
            is_generated=False,
            **compute(e, source),
        )
        row["eligible_for_model"] = bool(
            pd.notna(minutes)
            and minutes >= cfg["minimum_minutes"]
            and label != "UNKNOWN"
            and (not cfg["exclude_goalkeepers_from_model"] or label != "GK")
            and first["position_basis"] == "observed_match_interval"
            and share >= cfg.get("minimum_dominant_position_share", 0.8)
        )
        for feature in COUNTS + ["carry_distance", "xg"]:
            row[feature + "_per90"] = per90(row[feature], minutes)
        rows.append(row)
        # Allocate events to chronological position intervals, not the dominant match label.
        for position, intervals in group.groupby("normalized_position"):
            if source == "statsbomb":
                mask = pd.Series(False, index=e.index)
                for interval in intervals.itertuples():
                    mask |= e.elapsed_seconds.ge(
                        interval.position_start_minute * 60
                    ) & e.elapsed_seconds.lt(interval.position_end_minute * 60)
                pe = e[mask]
            else:
                pe = e
                position = "UNKNOWN"
            part = {
                **row,
                "normalized_position": position,
                "position_group": taxonomy()[0]["groups"][position],
                "minutes_played": intervals.minutes_played.sum(min_count=len(intervals)),
                "started": bool(intervals.started.any()),
                **compute(pe, source),
            }
            position_rows.append({k: v for k, v in part.items() if not k.endswith("_per90")})
    inputs = [
        store.root / name for name, entry in store.entries.items() if entry["source"] == source
    ]
    store.save_table(pd.DataFrame(rows), f"{source}/player_match_features.parquet", inputs)
    store.save_table(
        pd.DataFrame(position_rows), f"{source}/player_match_position_features.parquet", inputs
    )
    return "features_built"


def build_research(store, sources=None):
    cfg = load_config("pipeline", store.root)
    frames, parts, intervals = [], [], []
    for source in sources if sources is not None else cfg["primary_sources"]:
        base = store.root / "data/processed" / source
        if (base / "player_match_features.parquet").exists():
            frames.append(pd.read_parquet(base / "player_match_features.parquet"))
            parts.append(pd.read_parquet(base / "player_match_position_features.parquet"))
            intervals.append(pd.read_parquet(base / "player_match_positions.parquet"))
    if not frames:
        raise ValueError("No processed primary sources")
    features = concat_normalized(frames)
    positions = concat_normalized(parts)
    if not set(features.source).issubset({"statsbomb", "wyscout"}):
        raise ValueError("Source contamination")
    profiles = []
    for (source, pid, position), group in positions.groupby(
        ["source", "player_id", "normalized_position"]
    ):
        minutes = group.minutes_played.sum(min_count=len(group))
        row = {
            "source": source,
            "player_id": pid,
            "player_name": group.player_name.iloc[0],
            "normalized_position": position,
            "position_group": group.position_group.iloc[0],
            "position_basis": group.position_basis.iloc[0],
            "minutes_basis": group.minutes_basis.iloc[0],
            "matches": group.match_id.nunique(),
            "starts": int(group.started.sum()),
            "total_minutes": minutes,
            "match_ids": json.dumps(sorted(group.match_id.unique().tolist())),
            "first_observed_date": group.match_date.min(),
            "last_observed_date": group.match_date.max(),
            "is_generated": False,
            **lineage(group),
        }
        for feature in COUNTS + ["xg", "carry_distance"]:
            row[feature] = group[feature].sum(min_count=len(group))
            row[feature + "_per90"] = per90(row[feature], minutes)
        for feature in CONTINUOUS:
            if feature not in {"xg", "carry_distance", "pass_completion_pct"}:
                row[feature + "_match_mean"] = group[feature].mean()
        row["pass_completion_pct"] = (
            row["completed_passes"] / row["passes"] * 100 if row["passes"] else np.nan
        )
        profiles.append(row)
    profiles = pd.DataFrame(profiles)
    history = []
    for (source, pid), group in profiles.groupby(["source", "player_id"]):
        known = group[group.normalized_position.ne("UNKNOWN") & group.total_minutes.gt(0)]
        top = known[known.total_minutes.eq(known.total_minutes.max())] if len(known) else known
        primary = top.normalized_position.iloc[0] if len(top) == 1 else "UNKNOWN"
        history.append(
            {
                "source": source,
                "player_id": pid,
                "player_name": group.player_name.iloc[0],
                "positions_played": json.dumps(sorted(known.normalized_position.tolist())),
                "matches_by_position": json.dumps(
                    dict(zip(group.normalized_position, group.matches.astype(int)))
                ),
                "minutes_by_position": json.dumps(
                    {
                        r.normalized_position: r.total_minutes
                        if pd.notna(r.total_minutes)
                        else None
                        for r in group.itertuples()
                    }
                ),
                "primary_position": primary,
                "secondary_positions": json.dumps(
                    sorted(set(known.normalized_position) - {primary})
                ),
                "number_of_distinct_positions": len(known),
                "number_of_distinct_position_groups": known.position_group.nunique(),
                "is_multi_position_player": len(known) > 1,
                "primary_position_tied": len(top) > 1,
                "first_observed_date": group.first_observed_date.min(),
                "last_observed_date": group.last_observed_date.max(),
                "is_generated": False,
                **lineage(group),
            }
        )
    inputs = [
        store.root / name
        for name, entry in store.entries.items()
        if entry["source"] in features.source.unique()
    ]
    for name, frame in [
        ("player_match_features", features),
        ("player_position_profiles", profiles),
        ("player_position_history", pd.DataFrame(history)),
        ("player_match_positions", concat_normalized(intervals)),
    ]:
        store.save_table(frame, f"research/{name}.parquet", inputs)
    return "research_built"
