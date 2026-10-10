"""Stream large tracking tables to Parquet, retaining per-record provenance."""

import os

import pyarrow as pa
import pyarrow.parquet as pq

from positional_adaptability.core import write_json


def save_batches(store, batches, relative, inputs):
    path = store.root / "data/processed" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.part")
    writer = None
    count = 0
    try:
        for frame in batches:
            if frame.empty:
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema))
            count += len(frame)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"No observations for {relative}")
    os.replace(tmp, path)
    output = path.relative_to(store.root).as_posix()
    for item in inputs:
        key = item.relative_to(store.root).as_posix()
        store.entries[key]["output_datasets"] = sorted(
            set(store.entries[key]["output_datasets"] + [output])
        )
    write_json(store.path, store.entries)
    store.export_manifest()
    return count
