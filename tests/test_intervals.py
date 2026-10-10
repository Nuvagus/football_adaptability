"""Minimal state-machine fixtures, explicitly not research observations."""

from positional_adaptability.processing.statsbomb_intervals import reconstruct


class TechnicalStore:
    def provenance(self, source, path, record_id):
        return {"source": source, "source_file": "technical-fixture", "source_record_id": record_id}


def event(index, time, kind, **kwargs):
    return {
        "id": f"technical-{index}",
        "index": index,
        "period": 1,
        "timestamp": time,
        "type": {"name": kind},
        "team": {"id": "A"},
        **kwargs,
    }


def test_substitution_unknown_and_dismissal_no_assumed_position():
    player = {"id": "fixture-1", "name": "technical fixture 1"}
    replacement = {"id": "fixture-2", "name": "technical fixture 2"}
    position = {"id": 4, "name": "Center Back"}
    events = [
        event(
            1,
            "00:00:00",
            "Starting XI",
            tactics={"lineup": [{"player": player, "position": position}]},
        ),
        event(
            2,
            "00:10:00",
            "Substitution",
            player=player,
            position=position,
            substitution={"replacement": replacement},
        ),
        event(
            3,
            "00:20:00",
            "Bad Behaviour",
            player=replacement,
            bad_behaviour={"card": {"name": "Red Card"}},
        ),
    ]
    rows = reconstruct(
        events, [], {1: 1800}, {}, TechnicalStore(), None, {"A": "fixture A", "B": "fixture B"}
    )
    assert [r["minutes_played"] for r in rows] == [10, 10]
    assert rows[1]["normalized_position"] == "UNKNOWN"
    assert rows[1]["end_reason"] == "Red Card"


def test_event_order_and_temporary_absence():
    player = {"id": "fixture-1", "name": "technical fixture"}
    position = {"id": 4, "name": "Center Back"}
    events = [
        event(
            1,
            "00:00:00",
            "Starting XI",
            tactics={"lineup": [{"player": player, "position": position}]},
        ),
        event(4, "00:15:00", "Player On", player=player, position=position),
        event(3, "00:10:00", "Player Off", player=player, position=position),
    ]
    rows = reconstruct(
        events, [], {1: 1800}, {}, TechnicalStore(), None, {"A": "fixture A", "B": "fixture B"}
    )
    assert sum(r["minutes_played"] for r in rows) == 25
