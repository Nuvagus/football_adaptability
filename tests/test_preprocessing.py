"""Isolated technical records exercise cleaning decisions, never research ingestion."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from positional_adaptability.core import load_config
from positional_adaptability.processing.preprocessing import (
    KEY,
    TOTALS,
    assist_counts,
    check_identity_map,
    checked_reference,
    clean_matches,
    identifier,
    season_statistics,
    validate_cleaned,
)
from positional_adaptability.processing.preprocessing_reports import grouped_missingness


def technical_match(**changes):
    row = {
        "source": "statsbomb",
        "match_id": "technical-match",
        "player_id": "technical-player",
        "team_id": "technical-team",
        "competition_id": "43",
        "competition": "technical-competition",
        "competition_type": "national_team_competition",
        "season_id": "106",
        "season": "2022",
        "source_file": '["technical-fixture"]',
        "source_record_id": '["technical-record"]',
        "ingestion_timestamp": "2022-01-01",
        "transformation_version": "technical-test",
        "match_date": "2022-12-01",
        "player_name": "Technical Player",
        "team": "Technical Team",
        "is_generated": False,
        "minutes_played": 45,
        "match_duration_minutes": 100,
        "dominant_position_share": 1,
        "normalized_position": "CM",
        "source_position": "Center Midfield",
        "position_basis": "observed_match_interval",
        "started": True,
        "passes": 10,
        "completed_passes": 8,
        "goals": 1,
        "shots": 2,
        "assists": 1,
    }
    row.update(changes)
    return row


def identities():
    return pd.DataFrame(
        {
            "source": ["statsbomb", "wyscout", "transfermarkt"],
            "source_player_id": ["technical-player"] * 3,
            "canonical_player_id": [
                s + ":technical-player" for s in ["statsbomb", "wyscout", "transfermarkt"]
            ],
            "matched_to": [None] * 3,
            "manually_verified": [False] * 3,
        }
    )


def clean(records, cfg=None):
    return clean_matches(pd.DataFrame(records), identities(), cfg or load_config("pipeline"))


def intervals_for(matches):
    return matches[
        KEY
        + ["competition_id", "season_id", "normalized_position", "minutes_played", "position_basis"]
    ].copy()


def test_exact_duplicates_removed_conflicting_keys_all_quarantined():
    original = technical_match()
    frame, quarantine, _, counts = clean([original, original])
    assert len(frame) == 1 and quarantine.empty
    assert counts["exact_duplicate_rows_removed"] == 1
    frame, quarantine, _, counts = clean([original, technical_match(goals=2)])
    assert frame.empty and len(quarantine) == 2
    assert quarantine.exclusion_reasons.str.contains("conflicting_player_match_key").all()


@pytest.mark.parametrize(
    "column", ["source", "match_id", "player_id", "team_id", "source_file", "season_id"]
)
def test_missing_essential_identifier_is_quarantined(column):
    frame, quarantine, _, _ = clean([technical_match(**{column: " "})])
    assert frame.empty and len(quarantine) == 1


@pytest.mark.parametrize("minutes", [-1, np.inf, "not numeric", 101])
def test_invalid_minutes_never_enter_clean_data(minutes):
    frame, quarantine, _, _ = clean([technical_match(minutes_played=minutes)])
    assert frame.empty and len(quarantine) == 1


def test_missing_minutes_and_unavailable_metrics_are_not_zero():
    frame, quarantine, _, _ = clean(
        [
            technical_match(
                source="wyscout",
                competition_id="28",
                season_id="10078",
                season="10078",
                match_date="2018-07-01",
                minutes_played=None,
                dominant_position_share=None,
                normalized_position="UNKNOWN",
                position_basis="generic_profile_role_not_match_position",
            )
        ]
    )
    assert len(frame) == 1 and quarantine.empty
    assert frame.season.iloc[0] == "2018" and frame.source_season.iloc[0] == "10078"
    assert frame.minutes_played.isna().all() and frame.goals_per90.isna().all()
    assert frame.xg.isna().all() and not frame.eligible_for_model.any()


def test_numeric_conversion_rates_and_invalid_cells():
    frame, quarantine, issues, _ = clean(
        [
            technical_match(
                minutes_played="45",
                passes="10",
                completed_passes=11,
                assists=-2,
                goals="1",
                interceptions="bad",
                pressures=np.inf,
                tackles=0.5,
            )
        ]
    )
    assert quarantine.empty
    assert frame.goals_per90.iloc[0] == 2
    assert (
        frame[["completed_passes", "assists", "interceptions", "pressures", "tackles"]]
        .isna()
        .all()
        .all()
    )
    assert frame.pass_completion_pct.isna().all()
    assert len(issues) == 5


def test_zeros_are_valid_but_zero_denominators_are_undefined():
    frame, _, _, _ = clean(
        [technical_match(minutes_played=0, passes=0, completed_passes=0, goals=0, shots=0)]
    )
    assert frame.goals.iloc[0] == 0
    assert frame.goals_per90.isna().all() and frame.pass_completion_pct.isna().all()
    assert not frame.eligible_for_model.any()


def test_existing_mapping_and_unrecognized_position():
    frame, _, issues, _ = clean([technical_match(normalized_position="not-a-position")])
    assert frame.normalized_position.iloc[0] == "UNKNOWN"
    assert not frame.eligible_for_model.any() and len(issues) == 1
    frame, _, _, _ = clean(
        [technical_match(source="transfermarkt", season_id="2022", source_position="Left-Back")]
    )
    assert frame.normalized_position.iloc[0] == "FB_WB"


def test_season_mapping_dates_and_provider_outliers():
    frame, quarantine, _, _ = clean([technical_match(season_id="unmapped")])
    assert frame.empty and "unmapped_or_invalid_season" in quarantine.exclusion_reasons.iloc[0]
    frame, _, _, _ = clean([technical_match(match_date="2023-01-01")])
    assert frame.empty
    frame, _, _, _ = clean(
        [technical_match(source="transfermarkt", season_id="2022", match_date="2024-02-25")]
    )
    assert len(frame) == 1 and frame.season_date_outlier.iloc[0]
    assert frame.season.iloc[0] == "2022"


def test_identity_map_rejects_ambiguity_namespace_changes_and_unreviewed_links():
    original = identities()
    assert len(check_identity_map(original)) == 3
    changed = original.iloc[[0]].assign(canonical_player_id="somebody-else")
    with pytest.raises(ValueError, match="Ambiguous"):
        check_identity_map(pd.concat([original, changed]))
    with pytest.raises(ValueError, match="namespaces"):
        check_identity_map(changed)
    with pytest.raises(ValueError, match="Unverified"):
        check_identity_map(original.assign(matched_to="another-source:1"))
    frame, _, _, _ = clean([technical_match(player_id="unregistered")])
    assert len(frame) == 1 and not frame.identity_in_registry.any()
    assert not frame.eligible_for_model.any()


def test_reference_joins_cannot_multiply_rows_and_id_normalization_preserves_zeroes():
    with pytest.raises(ValueError, match="Ambiguous"):
        checked_reference(pd.DataFrame({"id": [1, "1"], "value": [2, 3]}), ["id"], "test")
    assert identifier(pd.Series([" 001 ", 123.0, None])).tolist()[:2] == ["001", "123"]


def test_season_totals_use_weighted_rates_and_keep_coverage():
    matches, _, _, _ = clean(
        [
            technical_match(
                minutes_played=30, goals=1, passes=10, completed_passes=8, assists=None
            ),
            technical_match(
                match_id="second",
                minutes_played=90,
                goals=0,
                passes=30,
                completed_passes=30,
                team_id="second-club",
            ),
        ]
    )
    seasons = season_statistics(matches, intervals_for(matches))
    row = seasons.iloc[0]
    assert row.appearances == 2 and row.minutes_played == 120
    assert row.goals_per90 == 0.75 and row.pass_completion_pct == 95
    assert pd.isna(row.assists) and row.assists_observed_matches == 1
    assert row.team_count == 2 and row.multiple_teams_observed
    assert pd.isna(row.transfer_destination_tier)
    assert validate_cleaned(matches, seasons)["aggregation_and_rates_verified"]
    seasons.loc[0, "goals_per90"] = 99
    with pytest.raises(ValueError, match="per-90"):
        validate_cleaned(matches, seasons)


def test_seasons_and_competitions_are_never_pooled_or_backfilled():
    cfg = copy.deepcopy(load_config("pipeline"))
    cfg["preprocessing"]["season_labels"]["statsbomb"].update(
        {"43:next": "2023", "other:106": "2022"}
    )
    first = technical_match(goals=1)
    matches, _, _, _ = clean(
        [
            first,
            technical_match(
                match_id="future", season_id="next", match_date="2023-12-01", goals=20, shots=20
            ),
            technical_match(match_id="other-cup", competition_id="other", goals=10, shots=10),
        ],
        cfg,
    )
    seasons = season_statistics(matches, intervals_for(matches))
    assert len(seasons) == 3
    original_season = seasons[seasons.season_key.eq("statsbomb:43:106")].iloc[0]
    assert original_season.goals == 1 and original_season.appearances == 1
    assert original_season.last_match_date == pd.Timestamp("2022-12-01")


def test_grouped_missingness_has_actual_denominators():
    frame, _, _, _ = clean([technical_match(assists=None), technical_match(match_id="second")])
    missing = grouped_missingness({"test": frame})
    row = missing[missing.feature.eq("assists")].iloc[0]
    assert row.rows == 2 and row.missing_count == 1 and row.missing_pct == 50


def test_unavailable_tiers_remain_distinct_from_position_exposure():
    matches, _, _, _ = clean(
        [technical_match(), technical_match(match_id="second", normalized_position="DM")]
    )
    seasons = season_statistics(matches, intervals_for(matches))
    assert seasons.has_multiple_observed_positions.iloc[0]
    assert seasons.transfer_destination_tier.isna().all()
    assert matches.transfer_destination_tier.isna().all()
    assert all(c in seasons for c in TOTALS)


@pytest.mark.parametrize(
    "source,payload",
    [
        ("statsbomb", {"pass": {"goal_assist": True}}),
        ("wyscout", {"tags": [{"id": 301}]}),
    ],
)
def test_assists_use_explicit_source_flags_exclude_shootouts(tmp_path, source, payload):
    directory = tmp_path / "data/processed" / source
    directory.mkdir(parents=True)
    rows = [
        {
            "source": source,
            "match_id": "technical",
            "player_id": "technical",
            "raw_event_id": str(i),
            "period": period,
            "raw_payload_json": json.dumps(p),
        }
        for i, (period, p) in enumerate([(1, payload), (2, {}), (5, payload)])
    ]
    pd.DataFrame(rows).to_parquet(directory / "events_normalized.parquet")
    result = assist_counts(SimpleNamespace(root=tmp_path), source)
    assert result.assists.tolist() == [1]


def test_inconsistent_context_for_same_match_is_quarantined():
    matches, quarantine, _, _ = clean(
        [
            technical_match(),
            technical_match(player_id="another-player", match_date="2022-12-02"),
        ]
    )
    assert matches.empty and len(quarantine) == 2
    assert quarantine.exclusion_reasons.str.contains("conflicting_match_context").all()


def test_missing_start_status_is_not_reported_as_zero_starts():
    matches, _, _, _ = clean([technical_match(started=None)])
    seasons = season_statistics(matches, intervals_for(matches))
    assert matches.started.isna().all() and seasons.starts.isna().all()
    matches, _, _, _ = clean([technical_match(started="false", is_generated="false")])
    assert len(matches) == 1 and not matches.started.iloc[0]


def test_unknown_generation_status_is_quarantined():
    matches, quarantine, _, _ = clean([technical_match(is_generated=None)])
    assert matches.empty and len(quarantine) == 1
