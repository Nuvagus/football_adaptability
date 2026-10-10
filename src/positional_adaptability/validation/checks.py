def duplicate_count(frame, keys):
    return int(frame.duplicated(keys).sum())


def validate_minutes(frame):
    known = frame.minutes_played.notna()
    return int(
        (
            known
            & (
                frame.minutes_played.lt(0)
                | frame.minutes_played.gt(frame.match_duration_minutes + 0.05)
            )
        ).sum()
    )


def research_guard(frame):
    if not set(frame.source).issubset({"statsbomb", "wyscout"}):
        raise ValueError("Only observed StatsBomb/Wyscout event research rows are allowed")
    if "is_generated" not in frame or frame.is_generated.isna().any() or frame.is_generated.any():
        raise ValueError("Synthetic/generated research observations prohibited")
    if frame[["source_file", "source_record_id"]].isna().any().any():
        raise ValueError("Research record without provenance")


def validate_primary(features, positions):
    research_guard(features)
    errors = []
    if duplicate_count(features, ["source", "match_id", "player_id"]):
        errors.append("Duplicate player-match keys")
    if validate_minutes(features) or validate_minutes(positions):
        errors.append("Impossible playing minutes")
    if features.loc[features.eligible_for_model, "normalized_position"].eq("UNKNOWN").any():
        errors.append("Unknown label marked eligible")
    observed = positions[positions.source.eq("statsbomb")]
    for _, group in observed.groupby(["source", "match_id", "player_id"]):
        ordered = group.sort_values(["position_start_minute", "position_end_minute"])
        ends = ordered.position_end_minute.shift()
        if (ordered.position_start_minute < ends - 1e-8).any():
            errors.append("Overlapping position intervals")
            break
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "duplicate_player_matches": 0,
        "invalid_minutes": 0,
        "overlapping_intervals": 0,
        "unknown_player_match_positions": int(features.normalized_position.eq("UNKNOWN").sum()),
        "missing_minutes": int(features.minutes_played.isna().sum()),
        "missingness_pct": (features.isna().mean() * 100).round(4).to_dict(),
        "eligible_for_model": int(features.eligible_for_model.sum()),
    }


def coordinate_diagnostics(events):
    return {
        name: int((events[name].notna() & ~events[name].between(0, 100)).sum())
        for name in ["x", "y", "end_x", "end_y"]
    }


def summarize_parquet(path):
    import pyarrow.parquet as pq

    return {
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "columns": pq.ParquetFile(path).schema_arrow.names,
    }
