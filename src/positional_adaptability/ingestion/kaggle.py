"""Use only the official authenticated Kaggle API; never read credentials into logs."""

import os
from pathlib import Path

from positional_adaptability.core import load_registry
from positional_adaptability.ingestion.manual import ingest_native


def credentials_present():
    directory = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    return bool(
        os.getenv("KAGGLE_API_TOKEN")
        or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
        or (directory / "kaggle.json").exists()
        or (directory / "access_token").exists()
    )


def download(store, source):
    if not credentials_present():
        return "manual_access_required"
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    directory = store.root / "data/raw" / source
    directory.mkdir(parents=True, exist_ok=True)
    dataset = load_registry(store.root)[source]["download_url"]
    if not list(directory.glob("*.zip")):
        api.dataset_download_files(dataset, path=directory, quiet=False, unzip=False)
    for path in directory.glob("*.zip"):
        store.register(source, path, f"https://www.kaggle.com/datasets/{dataset}")
    return "downloaded"


def normalize(store, source):
    return ingest_native(store, source)
