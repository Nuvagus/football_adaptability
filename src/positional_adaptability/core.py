"""Configuration, immutable downloads, atomic outputs and raw-file provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_config(name, root=ROOT):
    with (root / "config" / f"{name}.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_registry(root=ROOT):
    sources = load_config("sources", root)
    required = {
        "source_id",
        "source_type",
        "official_url",
        "licence",
        "research_usage",
        "included_in_primary_dataset",
        "manual_access_required",
    }
    for key, source in sources.items():
        if required - source.keys() or key != source["source_id"]:
            raise ValueError(f"Invalid source registry entry: {key}")
    return sources


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def session():
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "football-positional-adaptability-research/0.1"
    return s


class Store:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.path = self.root / "data/interim/download_manifest.json"
        self.entries = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        )
        self.http = session()

    def register(self, source, path, url, retrieval_timestamp=None):
        path = Path(path)
        relative = path.relative_to(self.root).as_posix()
        previous = self.entries.get(relative)
        checksum = sha256(path)
        if previous and previous["sha256"] != checksum:
            raise ValueError(f"Raw file changed: {relative}. Preserve it and use a new snapshot.")
        if not previous:
            self.entries[relative] = {
                "source": source,
                "original_url": url,
                "local_file": relative,
                "file_size": path.stat().st_size,
                "sha256": checksum,
                "retrieval_timestamp": retrieval_timestamp or utc_now(),
                "processing_script": f"positional_adaptability.ingestion.{source}",
                "output_datasets": [],
            }
            write_json(self.path, self.entries)
        return path

    def download(self, source, url, relative):
        path = self.root / "data/raw" / source / relative
        key = path.relative_to(self.root).as_posix()
        if path.exists():
            if key not in self.entries:
                raise ValueError(
                    f"Unregistered local file: {path}; register as manual import explicitly"
                )
            if self.entries[key]["original_url"] != url:
                raise ValueError(
                    f"Cached URL differs from requested snapshot: {key}. Use a separate raw snapshot."
                )
            return self.register(source, path, url)
        path.parent.mkdir(parents=True, exist_ok=True)
        LOG.info("Downloading %s: %s", source, relative)
        tmp = path.with_suffix(path.suffix + ".part")
        with self.http.get(url, timeout=(20, 180), stream=True) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        os.replace(tmp, path)
        return self.register(source, path, url)

    def json(self, source, url, relative):
        return json.loads(self.download(source, url, relative).read_text(encoding="utf-8"))

    def provenance(self, source, path, record_id):
        rel = Path(path).relative_to(self.root).as_posix()
        entry = self.entries[rel]
        return {
            "source": source,
            "source_file": rel,
            "source_record_id": str(record_id),
            "ingestion_timestamp": entry["retrieval_timestamp"],
            "transformation_version": VERSION,
        }

    def save_table(self, frame, relative, inputs):
        path = self.root / "data/processed" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.part")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        output = path.relative_to(self.root).as_posix()
        for item in inputs:
            rel = Path(item).relative_to(self.root).as_posix()
            if rel not in self.entries:
                raise ValueError(f"Missing provenance: {rel}")
            self.entries[rel]["output_datasets"] = sorted(
                set(self.entries[rel]["output_datasets"] + [output])
            )
        write_json(self.path, self.entries)
        self.export_manifest()
        LOG.info("Wrote %s (%s rows)", relative, len(frame))
        return path

    def export_manifest(self):
        target = self.root / "data/processed/provenance_manifest.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {**row, "output_datasets": json.dumps(row["output_datasets"])}
            for row in self.entries.values()
        ]
        pd.DataFrame(rows).to_csv(target, index=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
