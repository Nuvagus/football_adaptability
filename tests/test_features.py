"""Minimal non-research technical fixtures test missingness and aggregation semantics."""

import math

import pandas as pd

from positional_adaptability.features.aggregate import concat_normalized, summarize_position
from positional_adaptability.features.events import compute


def technical_event(**changes):
    record = {
        "period": 1,
        "event_type": "Pass",
        "event_subtype": None,
        "outcome": None,
        "x": 40.0,
        "y": 50.0,
        "end_x": 60.0,
        "end_y": 50.0,
        "pass_completed": True,
        "is_cross": False,
        "is_key_pass": False,
        "xg": None,
        "is_take_on": False,
        "is_sliding_tackle": False,
        "is_interception": False,
    }
    record.update(changes)
    return record


def test_no_missing_coordinate_imputation_and_no_shootout_counts():
    events = pd.DataFrame(
        [
            technical_event(),
            technical_event(end_x=None),
            technical_event(period=5, event_type="Shot", outcome="Goal", xg=0.5),
        ]
    )
    features = compute(events, "statsbomb")
    assert features["passes"] == 2
    assert features["completed_passes"] == 2
    assert features["shots"] == 0
    assert features["xg"] == 0
    assert math.isnan(features["forward_passes"])
    assert features["coordinate_complete_passes"] == 1


def test_unsupported_measurement_is_missing_not_zero():
    features = compute(pd.DataFrame([technical_event()]), "wyscout")
    assert math.isnan(features["carries"])
    assert math.isnan(features["xg"])
    assert features["shots"] == 0
    assert features["passes"] == 1


def test_dominant_position_tie_not_arbitrarily_resolved():
    frame = pd.DataFrame({"normalized_position": ["CB", "DM"], "minutes_played": [30.0, 30.0]})
    assert summarize_position(frame) == ("UNKNOWN", 0.5)


def test_schema_promotion_preserves_missing_values_and_row_count():
    a = pd.DataFrame({"source": ["technical-a"], "value": [2.0]})
    b = pd.DataFrame({"source": ["technical-b"], "value": [None]})
    result = concat_normalized([a, b])
    assert len(result) == 2
    assert result.value.isna().sum() == 1
