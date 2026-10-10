"""Technical payload fixtures only, never football observations."""

import io
import json

from positional_adaptability.ingestion.manual import native_records


def test_native_csv_preserves_empty_strings():
    records = list(native_records(io.BytesIO(b"column,optional\ntechnical,\n"), "schema.csv"))
    assert records == [("0", {"column": "technical", "optional": ""})]


def test_native_unknown_nested_json_is_not_guessed_into_events():
    payload = {"unknown": {"nested": ["technical"]}}
    records = list(native_records(io.BytesIO(json.dumps(payload).encode()), "schema.json"))
    assert records == [("document", payload)]


def test_native_json_array_streams_individual_original_objects():
    records = list(
        native_records(io.BytesIO(b'[{"schema_version":1},{"schema_version":2}]'), "schema.json")
    )
    assert [r[0] for r in records] == ["0", "1"]
