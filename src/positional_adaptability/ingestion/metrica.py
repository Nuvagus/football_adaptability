"""Synchronized real anonymized samples for tracking architecture development."""

import csv

import pandas as pd

from positional_adaptability.core import load_config
from positional_adaptability.ingestion.tracking import save_batches


def download(store):
    cfg = load_config("pipeline", store.root)["metrica"]
    base = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['revision']}"
    store.download("metrica", f"{base}/README.md", "README.md")
    store.download(
        "metrica", f"{base}/documentation/events-definitions.pdf", "events-definitions.pdf"
    )
    for game in cfg["games"]:
        for kind in ["RawEventsData", "RawTrackingData_Home_Team", "RawTrackingData_Away_Team"]:
            rel = f"Sample_Game_{game}/Sample_Game_{game}_{kind}.csv"
            store.download("metrica", f"{base}/data/{rel}", rel)
    return "downloaded"


def normalize(store):
    cfg = load_config("pipeline", store.root)["metrica"]
    for game in cfg["games"]:
        root = store.root / f"data/raw/metrica/Sample_Game_{game}"
        path = root / f"Sample_Game_{game}_RawEventsData.csv"
        events = pd.read_csv(path)
        prov = store.provenance("metrica", path, "")
        for key, value in prov.items():
            events[key] = events.index.astype(str) if key == "source_record_id" else value
        events["match_id"] = str(game)
        store.save_table(events, f"tracking/metrica/{game}_events.parquet", [path])
        for team in ["Home", "Away"]:
            path = root / f"Sample_Game_{game}_RawTrackingData_{team}_Team.csv"
            with path.open(newline="") as f:
                reader = csv.reader(f)
                next(reader)
                next(reader)
                names = next(reader)
            prov = store.provenance("metrica", path, "")

            def batches():
                for chunk in pd.read_csv(path, skiprows=3, header=None, chunksize=5000):
                    for col in range(3, len(names), 2):
                        identifier = names[col]
                        if identifier == "Ball" and team == "Away":
                            continue  # Synchronized ball is duplicated in Home and Away files.
                        frame = chunk[[0, 1, 2, col, col + 1]].copy()
                        frame.columns = ["period", "frame", "timestamp_seconds", "raw_x", "raw_y"]
                        frame = frame[frame.raw_x.notna() | frame.raw_y.notna()].copy()
                        if frame.empty:
                            continue
                        for key, value in prov.items():
                            frame[key] = (
                                ("row:" + frame.index.astype(str) + "/" + identifier)
                                if key == "source_record_id"
                                else value
                            )
                        frame["match_id"] = str(game)
                        frame["team"] = team if identifier != "Ball" else "ball"
                        frame["object_id"] = identifier
                        frame["x"] = frame.raw_x * 100
                        frame["y"] = frame.raw_y * 100
                        yield frame

            save_batches(
                store, batches(), f"tracking/metrica/{game}_{team.lower()}_tracking.parquet", [path]
            )
    return "processed"
