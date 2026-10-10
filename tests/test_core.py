"""Technical fixtures only: these are never read by the research pipeline."""

import json
import math

import pandas as pd
import pytest

from positional_adaptability.core import Store, load_registry, sha256
from positional_adaptability.processing.coordinates import coordinate_fields
from positional_adaptability.processing.minutes import event_elapsed, per90, period_lengths
from positional_adaptability.processing.positions import normalize_position
from positional_adaptability.validation.checks import (
    duplicate_count,
    research_guard,
    validate_minutes,
)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("Right Center Back", "CB"),
        ("Left Wing Back", "FB_WB"),
        ("Center Defensive Midfield", "DM"),
        ("CM", "CM"),
        ("CAM", "AM"),
        ("Left Midfield", "WINGER"),
        ("Secondary Striker", "FORWARD"),
        ("Goalkeeper", "GK"),
        (None, "UNKNOWN"),
        ("Defender", "UNKNOWN"),
        ("invented role", "UNKNOWN"),
    ],
)
def test_positions(label, expected):
    row = normalize_position(label, "technical_fixture", 7)
    assert row["normalized_position"] == expected
    assert row["source_position"] == label
    assert row["source_position_id"] == "7"


def test_coordinates_preserve_raw_and_missing():
    result = coordinate_fields([120, 80], [60, 40], "statsbomb")
    assert (result["x"], result["y"], result["end_x"], result["end_y"]) == (100, 100, 50, 50)
    assert result["raw_x"] == 120
    assert coordinate_fields(None, None, "wyscout")["x"] is None
    assert coordinate_fields([121, 40], None, "statsbomb")["x"] > 100


def test_per90():
    assert per90(10, 30) == 30
    assert math.isnan(per90(10, 0))
    assert math.isnan(per90(10, None))
    assert math.isnan(per90(None, 90))


def test_registry():
    sources = load_registry()
    assert len(sources) == 9
    assert not sources["last_row"]["included_in_primary_dataset"]
    assert sources["pff"]["manual_access_required"]


def test_duplicate_and_minutes_detection():
    frame = pd.DataFrame(
        {"key": ["test", "test"], "minutes_played": [30, 150], "match_duration_minutes": [100, 100]}
    )
    assert duplicate_count(frame, ["key"]) == 1
    assert validate_minutes(frame) == 1


def test_manifest_immutable(tmp_path):
    raw = tmp_path / "data/raw/test/schema.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("technical fixture; no football observations", encoding="utf-8")
    store = Store(tmp_path)
    store.register("test", raw, "https://example.invalid/schema")
    entry = next(iter(store.entries.values()))
    assert entry["sha256"] == sha256(raw)
    assert entry["file_size"] == raw.stat().st_size
    store.export_manifest()
    assert (tmp_path / "data/processed/provenance_manifest.csv").exists()
    raw.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw file changed"):
        store.register("test", raw, "https://example.invalid/schema")


def test_research_source_and_synthetic_guard():
    for source, generated in [("last_row", False), ("fifa21", False), ("statsbomb", True)]:
        with pytest.raises(ValueError):
            research_guard(pd.DataFrame({"source": [source], "is_generated": [generated]}))


def test_period_end_required_and_stoppage_included():
    events = [
        {"period": 1, "timestamp": "00:48:00.000", "type": {"name": "Half End"}},
        {"period": 2, "timestamp": "00:50:00.000", "type": {"name": "Half End"}},
    ]
    lengths = period_lengths(events)
    assert sum(lengths.values()) / 60 == 98
    assert event_elapsed({"period": 2, "timestamp": "00:01:00.000"}, lengths) == 49 * 60
    assert event_elapsed({"period": 5, "timestamp": "00:01:00.000"}, lengths) is None
    with pytest.raises(ValueError, match="Half End"):
        period_lengths([{"period": 1, "type": {"name": "Pass"}}])


def test_json_manifest_round_trip(tmp_path):
    path = tmp_path / "data/raw/test/header.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"columns": ["event_id", "period"]}))
    store = Store(tmp_path)
    store.register("test", path, "manual:test-schema")
    assert Store(tmp_path).entries == store.entries
