"""Restartable stages. Expected manual sources are nonfatal; real failures are visible."""

import argparse
import hashlib
import importlib
import logging
import sys

from positional_adaptability.core import (
    ROOT,
    Store,
    load_config,
    load_registry,
    read_json,
    sha256,
    utc_now,
    write_json,
)
from positional_adaptability.features.aggregate import build_research, build_source
from positional_adaptability.ingestion import kaggle
from positional_adaptability.processing.player_matching import build_identity_map

LOG = logging.getLogger(__name__)


def stage_fingerprint(store, source, stage):
    digest = hashlib.sha256(stage.encode())
    for path in sorted((store.root / "src").rglob("*.py")) + sorted(
        (store.root / "config").glob("*.yaml")
    ):
        digest.update(sha256(path).encode())
    for key, entry in sorted(store.entries.items()):
        if entry["source"] == source:
            digest.update(key.encode())
            digest.update(entry["sha256"].encode())
    return digest.hexdigest()


def run_stage(store, source, stage, force=False):
    if source in {"fifa21", "market_values"}:
        adapter = kaggle

        def invoke(name):
            return getattr(adapter, name)(store, source)
    else:
        adapter = importlib.import_module(f"positional_adaptability.ingestion.{source}")

        def invoke(name):
            return getattr(adapter, name)(store)

    if stage == "download":
        return invoke("download")
    checkpoint = store.root / f"data/interim/checkpoints/{source}_{stage}.json"
    fingerprint = stage_fingerprint(store, source, stage)
    if not force and checkpoint.exists():
        previous = read_json(checkpoint)
        if previous["fingerprint"] == fingerprint and all(
            (store.root / p).exists() for p in previous["outputs"]
        ):
            LOG.info("Cached %s %s", source, stage)
            return previous["status"]
    result = invoke("normalize") if stage == "normalize" else build_source(store, source)
    if result.startswith("processed") or result == "features_built":
        outputs = sorted(
            {
                output
                for entry in store.entries.values()
                if entry["source"] == source
                for output in entry["output_datasets"]
            }
        )
        write_json(checkpoint, {"fingerprint": fingerprint, "status": result, "outputs": outputs})
    return result


def main(default_stage="all"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list(load_registry()))
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "download",
            "normalize",
            "features",
            "research",
            "preprocess",
            "validate",
            "reports",
        ],
        default=default_stage,
    )
    parser.add_argument(
        "--force", action="store_true", help="Rebuild processed outputs; never overwrite raw files"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip download stage; require locally cached source files",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store = Store(ROOT)
    registry = load_registry()
    source_ids = [args.source] if args.source else list(registry)
    status_path = ROOT / "outputs/reports/source_status.json"
    statuses = read_json(status_path) if status_path.exists() else {}
    failures = []
    primary = load_config("pipeline")["primary_sources"]
    if args.stage in {"all", "download", "normalize", "features"}:
        for source in source_ids:
            record = {
                "source": source,
                "checked_at": utc_now(),
                "research_usage": registry[source]["research_usage"],
            }
            try:
                if args.stage in {"all", "download"} and not args.offline:
                    record["download"] = run_stage(store, source, "download", args.force)
                if args.stage in {"all", "normalize"}:
                    record["normalization"] = run_stage(store, source, "normalize", args.force)
                if args.stage in {"all", "features"} and source in primary:
                    record["features"] = run_stage(store, source, "features", args.force)
                record["status"] = record.get(
                    "normalization", record.get("download", record.get("features", "not_run"))
                )
            except Exception as exc:
                # Log the source/stage failure, continue independent sources, exit nonzero afterwards.
                LOG.exception("Source failed: %s", source)
                record["status"] = "failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
                failures.append(source)
            statuses[source] = {**statuses.get(source, {}), **record}
            if record["status"] != "failed":
                statuses[source].pop("error", None)
            write_json(status_path, statuses)
    if args.stage in {"all", "research"}:
        ready_sources = [s for s in primary if statuses.get(s, {}).get("status") != "failed"]
        build_research(store, sources=ready_sources)
        write_json(ROOT / "outputs/reports/identity_matching.json", build_identity_map(store))
    store.export_manifest()
    if args.stage in {"all", "validate", "reports"}:
        from positional_adaptability.reporting import generate_reports

        generate_reports(store, statuses)
    if args.stage in {"all", "preprocess"}:
        if failures:
            LOG.error("Preprocessing skipped because upstream stages failed")
        else:
            from positional_adaptability.processing.preprocessing import run_preprocessing

            run_preprocessing(store)
    if failures:
        LOG.error("Failed sources: %s; see outputs/reports/source_status.json", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
