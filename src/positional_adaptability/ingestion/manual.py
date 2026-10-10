"""Lossless native ingestion for legitimately obtained, uninspected optional sources.

No guessed semantic mapping: every row carries its original JSON/CSV payload.
"""

import bz2
import io
import json
import zipfile

import ijson
import pandas as pd

from positional_adaptability.core import load_registry, write_json
from positional_adaptability.ingestion.tracking import save_batches

SUFFIXES = (".csv", ".json", ".jsonl", ".jsonl.bz2", ".zip")


def native_records(stream, name):
    if name.endswith(".csv"):
        for chunk in pd.read_csv(stream, chunksize=5000, dtype=str, keep_default_na=False):
            for index, record in zip(chunk.index, chunk.to_dict("records")):
                yield str(index), record
    elif name.endswith((".jsonl", ".jsonl.bz2")):
        for index, line in enumerate(stream):
            if line.strip():
                yield str(index), json.loads(line)
    elif name.endswith(".json"):
        # Stream a top-level array. Preserve an unknown nested object as one original document.
        buffered = io.BufferedReader(stream) if not hasattr(stream, "peek") else stream
        if buffered.peek(1024).lstrip().startswith(b"["):
            for index, record in enumerate(ijson.items(buffered, "item")):
                yield str(index), record
        else:
            yield "document", json.load(buffered)


def ingest_native(store, source):
    root = store.root / "data/raw" / source
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(SUFFIXES))
    if not files:
        return "manual_access_required"
    schemas = {}
    for file_index, path in enumerate(files):
        store.register(source, path, load_registry(store.root)[source]["official_url"])
        prov = store.provenance(source, path, "")
        columns = set()

        def batches():
            batch = []

            def consume(stream, name):
                nonlocal batch
                for record_id, record in native_records(stream, name):
                    if isinstance(record, dict):
                        columns.update(record.keys())
                    batch.append(
                        {
                            **prov,
                            "source_record_id": f"{name}#{record_id}",
                            "raw_payload_json": json.dumps(record, ensure_ascii=False, default=str),
                        }
                    )
                    if len(batch) >= 5000:
                        yield pd.DataFrame(batch)
                        batch = []

            if path.suffix == ".zip":
                with zipfile.ZipFile(path) as archive:
                    for member in archive.namelist():
                        if member.endswith((".csv", ".json", ".jsonl")):
                            with archive.open(member) as stream:
                                yield from consume(stream, member)
            else:
                opener = bz2.open if path.name.endswith(".bz2") else open
                with opener(path, "rb") as stream:
                    yield from consume(stream, path.name)
            if batch:
                yield pd.DataFrame(batch)

        target = f"{'tracking' if source == 'pff' else 'auxiliary'}/{source}/native_{file_index:04d}.parquet"
        count = save_batches(store, batches(), target, [path])
        schemas[path.relative_to(root).as_posix()] = {
            "original_columns": sorted(columns),
            "rows": count,
            "output": target,
            "semantic_status": "native_only_pending_schema_review",
        }
    write_json(store.root / f"outputs/reports/{source}_schema_inventory.json", schemas)
    return "processed_native_pending_semantic_review"
