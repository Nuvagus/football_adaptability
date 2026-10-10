"""PFF request-form access is manual. The public announcement documents file types only."""

from positional_adaptability.ingestion.manual import ingest_native


def download(store):
    return "manual_access_required"


def normalize(store):
    return ingest_native(store, "pff")
