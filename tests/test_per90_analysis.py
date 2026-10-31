"""Synthetic technical fixtures only; never written to research data."""

import numpy as np
import pandas as pd
import pytest
from test_preprocessing import clean, intervals_for, technical_match

from positional_adaptability.core import load_config
from positional_adaptability.features.aggregate import KEY
from positional_adaptability.features.per90_features import (
    MINUTES_BASES,
    PROFILE_METRICS,
    event_coverage,
    flag_outliers,
    prepare_per90,
    quality_table,
    unique_appearances,
)
from positional_adaptability.processing.preprocessing import season_statistics
from positional_adaptability.visualization.positional_analysis import analyze_positions


def fixture_frame(**changes):
    changes.setdefault("minutes_basis", MINUTES_BASES[changes.get("source", "statsbomb")])
    return clean([technical_match(**changes)])[0]


def coverage_for(frame, n=10, audited=True):
    counts = frame[KEY].copy().assign(recorded_player_events=n)
    matches = frame[["source", "match_id"]].drop_duplicates().assign(event_match_audited=audited)
    return {"statsbomb": (counts, matches)}


def prepare(frame, n=10, audited=True):
    return prepare_per90(frame, load_config("pipeline"), coverage_for(frame, n, audited))


@pytest.mark.parametrize("minutes,expected", [(45, 4), (90, 2), (0, np.nan), (None, np.nan)])
def test_rates_missing_minutes_and_zero_denominators(minutes, expected):
    source = fixture_frame(minutes_played=minutes, shots=2)
    result = prepare(source)
    assert len(result) == 1
    assert np.isclose(result.shots_per90.iloc[0], expected, equal_nan=True)
    assert result.normalized_position.iloc[0] == source.normalized_position.iloc[0]
    assert result.player_id.iloc[0] == source.player_id.iloc[0]


def test_measured_zero_is_distinct_from_no_player_event_coverage():
    frame = fixture_frame(shots=0, goals=0)
    assert prepare(frame).shots_per90.iloc[0] == 0
    absent = prepare(frame, n=0)
    assert absent.shots_per90.isna().all() and absent.shots.isna().all()
    assert not absent.eligible_for_positional_analysis.any()
    assert absent.performance_coverage.iloc[0] == "no_attributable_player_events"
    assert prepare(frame, audited=False).shots_per90.isna().all()
    with pytest.raises(ValueError, match="coverage audit required"):
        prepare_per90(frame, load_config("pipeline"))


def test_duplicates_cannot_double_count_or_change_position_alignment():
    frame = fixture_frame()
    duplicate = pd.concat([frame, frame], ignore_index=True)
    assert len(unique_appearances(duplicate)) == 1
    conflict = frame.copy().assign(normalized_position="CB")
    with pytest.raises(ValueError, match="conflicting"):
        unique_appearances(pd.concat([frame, conflict]))
    shuffled = pd.concat(
        [frame.assign(match_id="b"), frame.assign(match_id="a", normalized_position="CB")]
    )
    result = prepare(shuffled)
    assert result.set_index("match_id").normalized_position.to_dict() == {"b": "CM", "a": "CB"}


def test_percentages_stay_separate_and_missing_counts_are_not_zero():
    result = prepare(fixture_frame(passes=10, completed_passes=8, shots=None, goals=None))
    assert result.pass_completion_pct.iloc[0] == 80
    assert result.completed_passes_per90.iloc[0] == 16
    assert result.shots_per90.isna().all()
    assert "pass_completion_pct_per90" not in result
    zero = prepare(fixture_frame(passes=0, completed_passes=0))
    assert zero.pass_completion_pct.isna().all()


def test_unreviewed_minutes_or_provider_and_identity_mismatch_fail_closed():
    frame = fixture_frame()
    for changes, message in [
        ({"source": "other"}, "Unreviewed provider"),
        ({"minutes_basis": "estimated_from_appearances"}, "playing-time"),
        ({"canonical_player_id": "wrong:player"}, "identity mismatch"),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare(frame.assign(**changes))


def test_transfermarkt_only_keeps_reviewed_statistics_and_never_enters_cohort():
    frame = fixture_frame(source="transfermarkt", season_id="2022", season="2022")
    result = prepare_per90(frame, load_config("pipeline"))
    assert result.goals_per90.iloc[0] == 2
    assert result.assists_per90.iloc[0] == 2
    assert result.shots_per90.isna().all()
    assert result.pass_completion_pct.isna().all()
    assert not result.eligible_for_positional_analysis.any()


def test_wyscout_preserves_counts_but_has_no_rates():
    frame = fixture_frame(
        source="wyscout",
        competition_id="28",
        season_id="10078",
        season="10078",
        match_date="2018-07-01",
        minutes_played=None,
    )
    counts = frame[KEY].assign(recorded_player_events=5)
    matches = frame[["source", "match_id"]].assign(event_match_audited=True)
    result = prepare_per90(frame, load_config("pipeline"), {"wyscout": (counts, matches)})
    assert result.shots.iloc[0] == 2
    assert not result.per90_available.any()
    assert result.filter(regex="_per90$").isna().all().all()


def test_season_rates_use_totals_and_propagate_missing_components():
    frame = pd.concat(
        [
            fixture_frame(match_id="a", minutes_played=30, shots=1),
            fixture_frame(match_id="b", minutes_played=90, shots=1),
        ],
        ignore_index=True,
    )
    matches = prepare(frame)
    season = season_statistics(matches, intervals_for(matches))
    assert season.shots_per90.iloc[0] == 1.5  # Not the unweighted mean 2.0.
    matches.loc[1, "shots"] = np.nan
    season = season_statistics(matches, intervals_for(matches))
    assert season.shots_per90.isna().all()
    assert season.shots_observed_matches.iloc[0] == 1
    other = matches.assign(
        source="transfermarkt", canonical_player_id="transfermarkt:technical-player"
    )
    both = pd.concat([matches, other], ignore_index=True)
    assert len(season_statistics(both, intervals_for(both))) == 2


def test_event_audit_rejects_conflicts_and_requires_observed_period_ends():
    rows = [
        {
            "source": "statsbomb",
            "match_id": "m",
            "player_id": "p",
            "raw_event_id": str(p),
            "period": p,
            "event_type": "Half End",
        }
        for p in [1, 2, 5]
    ]
    ev = pd.DataFrame(rows)
    counts, matches = event_coverage(ev, "statsbomb")
    assert counts.recorded_player_events.iloc[0] == 2  # Shootout excluded.
    assert matches.event_match_audited.all()
    ev.loc[1, "event_type"] = "Pass"
    assert not event_coverage(ev, "statsbomb")[1].event_match_audited.any()
    with pytest.raises(ValueError, match="conflicting event IDs"):
        event_coverage(pd.concat([ev, ev.iloc[[0]].assign(event_type="Pass")]), "statsbomb")
    with pytest.raises(ValueError, match="Mixed providers"):
        event_coverage(ev.assign(source="wyscout"), "statsbomb")


def analysis_fixture():
    frame = pd.concat(
        [fixture_frame(match_id=str(i), player_id=str(i)) for i in range(6)], ignore_index=True
    )
    frame["eligible_for_positional_analysis"] = True
    frame["normalized_position"] = ["CB"] * 3 + ["CM"] * 3
    for metric in PROFILE_METRICS:
        frame[metric] = [0, 1, 2, 3, 4, 5]
    return frame


def test_heatmap_uses_observation_scaling_and_explicit_missing_counts():
    frame = analysis_fixture()
    frame.loc[0, "shots_per90"] = np.nan
    frame["tackles_per90"] = 0
    analysis = analyze_positions(frame)
    expected = (1.5 - 3) / np.std([1, 2, 3, 4, 5])
    assert np.isclose(analysis["heatmap"].loc["CB", "shots_per90"], expected)
    assert analysis["heatmap"].tackles_per90.isna().all()  # Constant is not a zero z-score.
    summary = analysis["summary"].query("normalized_position == 'CB' and metric == 'shots_per90'")
    assert summary.valid_observations.iloc[0] == 2
    assert analysis["counts"].player_match_observations.sum() == 6
    frame.loc[0, "source"] = "wyscout"
    with pytest.raises(ValueError, match="single provider"):
        analyze_positions(frame)


def test_quality_denominators_and_outliers_are_review_flags_only():
    frame = analysis_fixture()
    frame.loc[0, "shots_per90"] = np.nan
    quality = quality_table(frame, "fixture", "all_retained")
    row = quality[quality.metric.eq("shots_per90")].iloc[0]
    assert row.valid_observations == 5 and row.total_observations == 6
    assert np.isclose(row.missing_percent, 100 / 6)
    frame = pd.concat([analysis_fixture()] * 5, ignore_index=True)
    frame.normalized_position = "CM"
    frame.loc[len(frame)] = frame.iloc[0]
    frame.loc[len(frame) - 1, "shots_per90"] = 1000
    frame.loc[len(frame) - 1, "eligible_for_positional_analysis"] = False
    original = frame.copy()
    flags, fences = flag_outliers(frame)
    assert (flags.metric.eq("shots_per90") & flags.value.eq(1000)).any()
    assert fences.reference_observations.eq(30).all()
    pd.testing.assert_frame_equal(frame, original)
