"""Offline Week 6 cleaning of observed appearances, with explicit exclusions.

Source tables and raw files are inputs only. Event measurements and Transfermarkt
validation statistics remain separate. Null is never a measured zero.
"""

import json
import logging

import numpy as np
import pandas as pd

from positional_adaptability.core import load_config, sha256, write_json
from positional_adaptability.features.aggregate import KEY, lineage, summarize_position
from positional_adaptability.features.events import CONTINUOUS, COUNTS
from positional_adaptability.processing.minutes import per90
from positional_adaptability.processing.player_matching import normalized_name
from positional_adaptability.processing.positions import normalize_position, taxonomy

LOG = logging.getLogger(__name__)
TOTALS = COUNTS + ["assists", "xg", "carry_distance"]
SEASON_KEY = ["source", "competition_id", "season_id", "player_id"]
REQUIRED = KEY + ["team_id", "competition_id", "season_id", "source_file", "source_record_id"]
STRING_IDS = list(dict.fromkeys(REQUIRED + ["appearance_id", "game_lineups_id"]))
ISSUE_COLUMNS = [
    "source",
    "match_id",
    "player_id",
    "input_row",
    "field",
    "original_value",
    "reason",
]


def identifier(series):
    """Preserve leading zeroes; undo only an integer ID's float serialization."""
    result = series.astype("string").str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return result.mask(result.str.casefold().isin(["", "nan", "none", "null", "<na>"]))


def checked_reference(frame, keys, name):
    frame = frame.drop_duplicates().copy()
    for key in keys:
        frame[key] = identifier(frame[key])
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Ambiguous or missing reference keys in {name}")
    return frame


def check_identity_map(identities):
    frame = checked_reference(identities, ["source", "source_player_id"], "identity map")
    expected = frame.source + ":" + frame.source_player_id
    if frame.canonical_player_id.isna().any() or not frame.canonical_player_id.eq(expected).all():
        raise ValueError("Identity map must preserve source namespaces")
    # This stage never consumes a cross-source link, even when reviewed.
    if (frame.matched_to.notna() & ~frame.manually_verified.eq(True)).any():
        raise ValueError("Unverified cross-source identity link")
    return frame


def assist_counts(store, source):
    """Read explicit assist annotations from the retained original event payloads."""
    events = pd.read_parquet(
        store.root / f"data/processed/{source}/events_normalized.parquet",
        columns=KEY + ["raw_event_id", "period", "raw_payload_json"],
    ).drop_duplicates()
    if events.duplicated(["source", "match_id", "raw_event_id"]).any():
        raise ValueError(f"Conflicting {source} events; cannot count assists safely")
    events = events[events.period.le(4) & events.player_id.notna()].copy()

    def flag(payload):
        record = json.loads(payload)
        if source == "statsbomb":
            return bool(record.get("pass", {}).get("goal_assist", False))
        if source == "wyscout":
            return any(tag["id"] == 301 for tag in record.get("tags", []))
        raise ValueError(f"Unsupported assist semantics: {source}")

    events["assists"] = events.raw_payload_json.map(flag).astype(int)
    return events.groupby(KEY, as_index=False).assists.sum()


def load_appearances(store):
    base = store.root / "data/processed"
    events = pd.read_parquet(base / "research/player_match_features.parquet")
    assists = pd.concat([assist_counts(store, s) for s in sorted(events.source.unique())])
    events = events.merge(assists, on=KEY, how="left", validate="many_to_one")
    # No events is insufficient evidence for a zero assist count. Leave null.
    events["competition_type"] = "national_team_competition"
    tm = pd.read_parquet(base / "transfermarkt/player_match_positions.parquet")
    # This mutable snapshot field must never become a historical predictor.
    tm = tm.drop(columns=["player_current_club_id"])
    games = pd.read_parquet(base / "transfermarkt/games.parquet")
    games = checked_reference(games, ["game_id"], "Transfermarkt games")
    games = games.rename(
        columns={
            "game_id": "match_id",
            "competition_id": "game_competition_id",
            "date": "game_date",
        }
    )
    cols = [
        "match_id",
        "season",
        "game_competition_id",
        "game_date",
        "home_club_id",
        "away_club_id",
        "home_club_name",
        "away_club_name",
    ]
    tm["match_id"] = identifier(tm.match_id)
    tm = tm.merge(games[cols], on="match_id", how="left", validate="many_to_one")
    tm["context_conflict"] = (
        tm.competition_id.ne(tm.game_competition_id)
        | tm.match_date.ne(tm.game_date)
        | ~(tm.team_id.eq(tm.home_club_id) | tm.team_id.eq(tm.away_club_id))
    )
    tm["team"] = tm.home_club_name.where(tm.team_id.eq(tm.home_club_id), tm.away_club_name)
    tm["season_id"] = identifier(tm.season)
    competitions = checked_reference(
        pd.read_parquet(base / "transfermarkt/competitions.parquet"),
        ["competition_id"],
        "Transfermarkt competitions",
    ).rename(columns={"name": "competition", "type": "competition_type"})
    tm = tm.merge(
        competitions[["competition_id", "competition", "competition_type", "country_name"]],
        on="competition_id",
        how="left",
        validate="many_to_one",
    )
    tm = tm.drop(
        columns=[
            "game_competition_id",
            "game_date",
            "home_club_id",
            "away_club_id",
            "home_club_name",
            "away_club_name",
        ]
    )
    tm["is_generated"] = False
    return events, tm


def clean_matches(frame, identities, cfg):
    """Remove exact copies, quarantine ambiguous rows, null invalid measurements.

    Nonessential bad cells do not destroy an otherwise useful appearance. Every
    changed invalid cell is logged with its original value and input row number.
    """
    input_rows = len(frame)
    exact = int(frame.duplicated().sum())
    out = frame.drop_duplicates().copy()
    out["input_row"] = out.index
    out = out.reset_index(drop=True)
    issues = []
    reasons = pd.Series("", index=out.index, dtype="string")

    def record(mask, field, reason):
        for index in out.index[mask.fillna(False)]:
            issues.append(
                {
                    **{k: out.at[index, k] for k in KEY},
                    "input_row": int(out.at[index, "input_row"]),
                    "field": field,
                    "original_value": str(out.at[index, field]),
                    "reason": reason,
                }
            )

    def reject(mask, reason):
        mask = mask.fillna(False)
        reasons.loc[mask] = reasons.loc[mask] + reason + ";"

    for column in STRING_IDS:
        if column in out:
            out[column] = identifier(out[column])
    for column in ["started", "is_generated"]:
        original = out[column].copy()
        values = (
            original.astype("string")
            .str.strip()
            .str.casefold()
            .map({"true": True, "false": False, "1": True, "0": False})
            .astype("boolean")
        )
        record(original.notna() & values.isna(), column, "unknown_boolean_set_missing")
        out[column] = values
    reject(out[REQUIRED].isna().any(axis=1), "missing_essential_identifier_or_provenance")
    reject(~out.source.isin(["statsbomb", "wyscout", "transfermarkt"]), "unsupported_source")
    reject(out.is_generated.ne(False).fillna(True), "generated_or_unverified_origin")
    reject(out.duplicated(KEY, keep=False), "conflicting_player_match_key")
    match_context = out.groupby(["source", "match_id"], dropna=False)[
        ["competition_id", "season_id", "match_date"]
    ].transform("nunique")
    reject(match_context.gt(1).any(axis=1), "conflicting_match_context")
    if "context_conflict" in out:
        reject(out.context_conflict, "appearance_game_context_conflict")
    for column in ["player_name", "team", "competition"]:
        out[column] = out[column].astype("string").str.strip().replace("", pd.NA)
    out["source_season"] = out.season.astype("string")
    labels = cfg["preprocessing"]["season_labels"]
    out["season"] = [
        str(row.season_id)
        if str(row.source) == "transfermarkt"
        else labels.get(str(row.source), {}).get(f"{row.competition_id}:{row.season_id}")
        for row in out.itertuples()
    ]
    out["season"] = out.season.astype("string")
    valid_season = out.season.str.fullmatch(r"\d{4}(?:/\d{4})?").fillna(False)
    for index in out.index[valid_season & out.season.str.contains("/", na=False)]:
        start, end = map(int, out.at[index, "season"].split("/"))
        valid_season.at[index] = end == start + 1
    reject(~valid_season, "unmapped_or_invalid_season")
    out["season_definition"] = np.where(
        out.source.eq("transfermarkt").fillna(False),
        "provider_season_code",
        "explicit_tournament_year",
    )
    out["competition_key"] = out.source + ":" + out.competition_id
    out["season_key"] = out.competition_key + ":" + out.season_id
    out["match_date"] = pd.to_datetime(out.match_date, errors="coerce", format="%Y-%m-%d")
    reject(out.match_date.isna(), "missing_or_invalid_match_date")
    start_year = pd.to_numeric(out.season.str[:4], errors="coerce")
    calendar_year = out.match_date.dt.year
    out["season_date_outlier"] = (
        calendar_year.lt(start_year)
        | calendar_year.gt(start_year + 1)
        | (out.source.ne("transfermarkt") & calendar_year.ne(start_year))
    )
    reject(out.source.ne("transfermarkt") & out.season_date_outlier, "tournament_year_conflict")
    # Provider domestic season codes can include delayed games. Flag, do not rewrite.
    out["canonical_player_id"] = out.source + ":" + out.player_id
    identity_keys = set(zip(identities.source, identities.source_player_id))
    out["identity_in_registry"] = [
        (s, p) in identity_keys for s, p in zip(out.source, out.player_id)
    ]
    out["normalized_player_name"] = out.player_name.map(
        lambda n: normalized_name(n) if pd.notna(n) else pd.NA
    )

    for column in ["minutes_played", "match_duration_minutes", "dominant_position_share"]:
        if column not in out:
            out[column] = np.nan
        original = out[column].copy()
        values = pd.to_numeric(original, errors="coerce")
        bad = (
            (original.notna() & values.isna())
            | (values.notna() & ~np.isfinite(values))
            | values.lt(0)
        )
        if column == "dominant_position_share":
            bad |= values.gt(1)
        record(bad, column, "invalid_numeric_value")
        if column == "minutes_played":
            reject(bad, "invalid_minutes")
        out[column] = values.mask(bad).astype(float)
    reject(
        out.minutes_played.gt(out.match_duration_minutes + 0.05), "minutes_exceed_match_duration"
    )
    reject(
        out.source.eq("transfermarkt") & out.minutes_played.gt(120), "provider_minutes_exceed_120"
    )

    metrics = list(dict.fromkeys(TOTALS + CONTINUOUS + ["yellow_cards", "red_cards"]))
    for column in metrics:
        if column not in out:
            out[column] = np.nan
        original = out[column].copy()
        values = pd.to_numeric(original, errors="coerce")
        bad = (
            (original.notna() & values.isna())
            | (values.notna() & ~np.isfinite(values))
            | values.lt(0)
        )
        if column in COUNTS + ["assists", "yellow_cards", "red_cards"]:
            bad |= values.mod(1).ne(0) & values.notna()
        if column in {
            "average_x",
            "average_y",
            "median_x",
            "median_y",
            "average_pass_origin_x",
            "average_pass_origin_y",
            "average_pass_destination_x",
            "average_pass_destination_y",
            "pass_completion_pct",
        }:
            bad |= values.gt(100)
        record(bad, column, "invalid_statistic_set_missing")
        out[column] = values.mask(bad).astype(float)
    for numerator, denominator in [
        ("completed_passes", "passes"),
        ("shots_on_target", "shots"),
        ("goals", "shots"),
        ("successful_dribbles", "dribbles"),
        ("xg", "shots"),
    ] + [
        (name, "passes")
        for name in [
            "forward_passes",
            "backward_passes",
            "lateral_passes",
            "long_passes",
            "crosses",
            "key_passes",
            "passes_into_final_third",
            "passes_into_penalty_area",
        ]
    ]:
        bad = out[numerator].gt(out[denominator])
        record(bad, numerator, f"exceeds_{denominator}_set_missing")
        out.loc[bad, numerator] = np.nan

    allowed = set(taxonomy()[0]["classes"]) | {"UNKNOWN"}
    bad_position = ~out.normalized_position.isin(allowed)
    record(bad_position, "normalized_position", "invalid_position_set_unknown")
    out.loc[bad_position, "normalized_position"] = "UNKNOWN"
    tm_mask = out.source.eq("transfermarkt")
    out.loc[tm_mask, "normalized_position"] = out.loc[tm_mask, "source_position"].map(
        lambda p: normalize_position(p if pd.notna(p) else None, "transfermarkt")[
            "normalized_position"
        ]
    )
    out["position_group"] = out.normalized_position.map(taxonomy()[0]["groups"])
    out["preprocessing_version"] = cfg["preprocessing"]["version"]
    # Missing tier definitions cannot be replaced by club changes or position labels.
    out["transfer_destination_tier"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["transfer_tier_status"] = "unavailable_rules_and_transfer_observations"
    failures = {
        "source_outside_primary_research": ~out.source.isin(cfg["primary_sources"]),
        "minutes_unavailable": out.minutes_played.isna(),
        "below_minimum_minutes": out.minutes_played.lt(cfg["minimum_minutes"]),
        "unknown_position": out.normalized_position.eq("UNKNOWN"),
        "position_not_observed_interval": out.position_basis.ne("observed_match_interval"),
        "dominant_position_share_unavailable_or_low": out.dominant_position_share.isna()
        | out.dominant_position_share.lt(cfg["minimum_dominant_position_share"]),
        "identity_not_in_registry": ~out.identity_in_registry,
    }
    if cfg["exclude_goalkeepers_from_model"]:
        failures["goalkeeper"] = out.normalized_position.eq("GK")
    out["position_model_exclusion_reasons"] = ""
    for reason, mask in failures.items():
        out.loc[mask, "position_model_exclusion_reasons"] += reason + ";"
    out["eligible_for_model"] = out.position_model_exclusion_reasons.eq("")
    quarantine = out[reasons.ne("")].copy()
    quarantine["exclusion_reasons"] = reasons[reasons.ne("")]
    clean = out[reasons.eq("")].copy()
    clean = derive_rates(clean)
    clean = clean.sort_values(KEY).reset_index(drop=True)
    counts = {
        "input_rows": input_rows,
        "exact_duplicate_rows_removed": exact,
        "quarantined_rows": len(quarantine),
        "clean_rows": len(clean),
        "invalid_cell_actions": len(issues),
        "quarantine_reasons": quarantine.exclusion_reasons.str.split(";")
        .explode()
        .loc[lambda s: s.ne("")]
        .value_counts()
        .to_dict(),
        "model_exclusions_nonexclusive": {
            reason: int(mask[reasons.eq("")].sum()) for reason, mask in failures.items()
        },
    }
    return clean, quarantine, pd.DataFrame(issues, columns=ISSUE_COLUMNS), counts


def derive_rates(frame):
    out = frame.copy()
    for column in TOTALS:
        out[column + "_per90"] = [per90(v, m) for v, m in zip(out[column], out.minutes_played)]
    out["pass_completion_pct"] = (100 * out.completed_passes / out.passes).where(out.passes.gt(0))
    return out


def season_statistics(matches, positions):
    """Totals use complete component observations and never pool different seasons."""
    valid_keys = matches[KEY + ["competition_id", "season_id"]]
    observed = positions[positions.position_basis.eq("observed_match_interval")].copy()
    observed = observed.drop(columns=["competition_id", "season_id"], errors="ignore").merge(
        valid_keys, on=KEY, how="inner", validate="many_to_one"
    )
    position_groups = dict(tuple(observed.groupby(SEASON_KEY))) if len(observed) else {}
    rows = []
    for key, group in matches.groupby(SEASON_KEY, sort=True):
        first = group.iloc[0]
        intervals = position_groups.get(key)
        role, share = (
            summarize_position(intervals) if intervals is not None else ("UNKNOWN", np.nan)
        )
        known = (
            intervals[intervals.minutes_played.gt(0) & intervals.normalized_position.ne("UNKNOWN")]
            if intervals is not None
            else None
        )
        row = {
            **dict(zip(SEASON_KEY, key)),
            **{
                c: first[c]
                for c in [
                    "canonical_player_id",
                    "competition_key",
                    "competition",
                    "competition_type",
                    "season_key",
                    "season",
                    "season_definition",
                    "preprocessing_version",
                ]
            },
            # Use the last name observed within this season, not a current profile.
            "player_name": group.sort_values(["match_date", "match_id"]).player_name.iloc[-1],
            "appearances": len(group),
            "starts": group.started.sum(min_count=len(group)),
            "team_ids": json.dumps(sorted(group.team_id.unique().tolist())),
            "team_count": group.team_id.nunique(),
            "multiple_teams_observed": group.team_id.nunique() > 1,
            "player_name_variants": group.player_name.dropna().nunique(),
            "first_match_date": group.match_date.min(),
            "last_match_date": group.match_date.max(),
            "minutes_played": group.minutes_played.sum(min_count=len(group)),
            "minutes_observed_matches": int(group.minutes_played.notna().sum()),
            "eligible_position_model_matches": int(group.eligible_for_model.sum()),
            "normalized_position": role,
            "dominant_position_share": share,
            "observed_positions": json.dumps(sorted(known.normalized_position.unique().tolist()))
            if known is not None
            else "[]",
            "has_multiple_observed_positions": known.normalized_position.nunique() > 1
            if known is not None
            else False,
            "position_basis": "observed_match_interval"
            if intervals is not None
            else "no_observed_position_intervals",
            "reported_position_labels": json.dumps(
                sorted(group.normalized_position.unique().tolist())
            ),
            "identity_in_registry": bool(group.identity_in_registry.all()),
            "season_date_outlier_matches": int(group.season_date_outlier.sum()),
            "transfer_destination_tier": None,
            "transfer_tier_status": "unavailable_rules_and_transfer_observations",
            "is_generated": False,
            **lineage(group),
        }
        for column in TOTALS:
            row[column] = group[column].sum(min_count=len(group))
            row[column + "_observed_matches"] = int(group[column].notna().sum())
        rows.append(row)
    if not rows:
        raise ValueError("No usable observations remain; no season output produced")
    result = derive_rates(pd.DataFrame(rows))
    result["transfer_destination_tier"] = result.transfer_destination_tier.astype("Int64")
    return result


def validate_cleaned(matches, seasons):
    """Executed against every output, independently of isolated unit tests."""
    if matches.duplicated(KEY).any() or seasons.duplicated(SEASON_KEY).any():
        raise ValueError("Duplicate output keys")
    if matches[REQUIRED + ["canonical_player_id", "match_date", "season"]].isna().any().any():
        raise ValueError("Missing essential output identifiers")
    if not matches.canonical_player_id.eq(matches.source + ":" + matches.player_id).all():
        raise ValueError("Player namespace mismatch")
    if not matches.normalized_position.isin(taxonomy()[0]["classes"] + ["UNKNOWN"]).all():
        raise ValueError("Invalid output position")
    if not matches.position_group.eq(
        matches.normalized_position.map(taxonomy()[0]["groups"])
    ).all():
        raise ValueError("Position group mismatch")
    if (
        matches.minutes_played.lt(0).any()
        or matches.minutes_played.gt(matches.match_duration_minutes + 0.05).any()
    ):
        raise ValueError("Invalid output minutes")
    if seasons.appearances.sum() != len(matches):
        raise ValueError("Season aggregation lost appearances")
    expected_totals = matches.groupby(SEASON_KEY)[TOTALS + ["minutes_played"]].agg(
        lambda s: s.sum(min_count=len(s))
    )
    actual_totals = seasons.set_index(SEASON_KEY)[expected_totals.columns].reindex(
        expected_totals.index
    )
    if not np.allclose(actual_totals, expected_totals, equal_nan=True):
        raise ValueError("Season totals do not match their own observed matches")
    for frame in [matches, seasons]:
        for column in TOTALS:
            values = frame[column]
            if values.lt(0).any() or (values.notna() & ~np.isfinite(values)).any():
                raise ValueError(f"Invalid output statistic {column}")
            if column in COUNTS + ["assists"] and (values.notna() & values.mod(1).ne(0)).any():
                raise ValueError(f"Fractional event count {column}")
            expected = (90 * values / frame.minutes_played).where(frame.minutes_played.gt(0))
            if not np.allclose(frame[column + "_per90"], expected, equal_nan=True):
                raise ValueError(f"Incorrect per-90 for {column}")
        expected_pct = (100 * frame.completed_passes / frame.passes).where(frame.passes.gt(0))
        if not np.allclose(frame.pass_completion_pct, expected_pct, equal_nan=True):
            raise ValueError("Incorrect pass completion percentage")
        if frame.transfer_destination_tier.notna().any():
            raise ValueError("Tier assigned without configured rules/transfer records")
    if matches.loc[matches.eligible_for_model, "identity_in_registry"].eq(False).any():
        raise ValueError("Unregistered identity marked eligible")
    if matches.groupby(["source", "competition_id", "season_id"]).season.nunique().gt(1).any():
        raise ValueError("Inconsistent season labels")
    return {
        "duplicate_keys": 0,
        "missing_essential_identifiers": 0,
        "invalid_output_minutes": 0,
        "aggregation_and_rates_verified": True,
        "unsupported_tiers_assigned": 0,
    }


def run_preprocessing(store):
    from positional_adaptability.processing.preprocessing_reports import (
        audit_inventory,
        write_reports,
    )

    cfg = load_config("pipeline", store.root)
    if cfg["preprocessing"]["transfer_tiers"]["status"] != "unavailable":
        raise ValueError(
            "Tier rules require review and dated transfer evidence before implementation"
        )
    # Verify the immutable snapshot before deriving any output.
    for path, entry in store.entries.items():
        if sha256(store.root / path) != entry["sha256"]:
            raise ValueError(f"Raw checksum mismatch: {path}")
    audit_inventory(store)
    identities = check_identity_map(
        pd.read_parquet(store.root / "data/processed/research/player_identity_map.parquet")
    )
    event_rows, tm_rows = load_appearances(store)
    positions = pd.read_parquet(
        store.root / "data/processed/research/player_match_positions.parquet"
    )
    outputs, summary, all_issues = {}, {}, []
    for label, frame in [("events", event_rows), ("transfermarkt", tm_rows)]:
        LOG.info("Cleaning %s appearances (%s rows)", label, len(frame))
        clean, quarantine, issues, counts = clean_matches(frame, identities, cfg)
        for source, source_file in (
            clean[["source", "source_file"]].drop_duplicates().itertuples(index=False, name=None)
        ):
            files = json.loads(source_file) if source_file.startswith("[") else [source_file]
            if not files or any(
                p not in store.entries or store.entries[p]["source"] != source for p in files
            ):
                raise ValueError("Appearance has unregistered or wrong-source raw provenance")
        seasons = season_statistics(clean, positions)
        counts["validation"] = validate_cleaned(clean, seasons)
        counts["player_season_rows"] = len(seasons)
        counts["players"] = clean.canonical_player_id.nunique()
        counts["eligible_position_model_matches"] = int(clean.eligible_for_model.sum())
        counts["season_date_outlier_matches"] = int(clean.season_date_outlier.sum())
        counts["missing_competition_name_matches"] = int(clean.competition.isna().sum())
        counts["unresolved_competition_ids"] = sorted(
            clean.loc[clean.competition.isna(), "competition_id"].unique().tolist()
        )
        counts["player_seasons_with_name_variants"] = int(seasons.player_name_variants.gt(1).sum())
        counts["player_seasons_with_multiple_teams"] = int(seasons.multiple_teams_observed.sum())
        sources = set(clean.source)
        inputs = [store.root / p for p, e in store.entries.items() if e["source"] in sources]
        names = {
            "matches": f"{label}_player_match_clean",
            "seasons": f"{label}_player_season",
            "quarantine": f"{label}_quarantined_matches",
        }
        for kind, data in [("matches", clean), ("seasons", seasons), ("quarantine", quarantine)]:
            store.save_table(data, f"research/{names[kind]}.parquet", inputs)
            if kind != "quarantine":
                outputs[names[kind]] = data
        all_issues.append(issues.assign(dataset=label))
        summary[label] = counts
    issues = pd.concat(all_issues, ignore_index=True)
    issues.to_csv(store.root / "outputs/reports/week_06_cleaning_issues.csv", index=False)
    summary["raw_files_sha256_verified"] = len(store.entries)
    summary["identity_registry_rows"] = len(identities)
    summary["accepted_cross_source_links_used"] = 0
    summary["transfer_tiers"] = cfg["preprocessing"]["transfer_tiers"]
    summary["configuration"] = cfg["preprocessing"]
    summary["eligibility_thresholds"] = {
        k: cfg[k]
        for k in [
            "minimum_minutes",
            "minimum_dominant_position_share",
            "exclude_goalkeepers_from_model",
        ]
    }
    write_reports(store, outputs, summary)
    write_json(store.root / "outputs/reports/week_06_quality.json", summary)
    LOG.info(
        "Week 6 preprocessing complete: %s",
        {
            k: v["clean_rows"]
            for k, v in summary.items()
            if isinstance(v, dict) and "clean_rows" in v
        },
    )
    return summary
