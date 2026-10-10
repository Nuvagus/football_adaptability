"""Tracking extension, isolated from the event research tables."""

import json

import pandas as pd

from positional_adaptability.core import load_config, read_json, write_json
from positional_adaptability.ingestion.tracking import save_batches
from positional_adaptability.processing.positions import normalize_position


def download(store):
    cfg = load_config("pipeline", store.root)["skillcorner"]
    base = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['revision']}"
    for name in ["README.md", "LICENSE"]:
        store.download("skillcorner", f"{base}/{name}", name)
    matches = store.json("skillcorner", f"{base}/data/matches.json", "matches.json")
    for match in sorted(matches, key=lambda m: m["id"])[: cfg["max_matches"]]:
        mid = match["id"]
        for kind in [
            "match.json",
            "dynamic_events.csv",
            "phases_of_play.csv",
            "tracking_extrapolated.jsonl",
        ]:
            rel = f"matches/{mid}/{mid}_{kind}"
            url = (
                f"{base}/data/{rel}"
                if "tracking" not in kind
                else f"https://media.githubusercontent.com/media/{cfg['repository']}/{cfg['revision']}/data/{rel}"
            )
            store.download("skillcorner", url, rel)
    return "downloaded"


def normalize(store):
    root = store.root / "data/raw/skillcorner"
    diagnostics = {
        "detected_player_observations": 0,
        "excluded_extrapolated_player_observations": 0,
    }
    for meta_path in sorted(root.glob("matches/*/*_match.json")):
        meta = read_json(meta_path)
        mid = str(meta["id"])
        players = []
        for p in meta["players"]:
            role = p.get("player_role") or {}
            players.append(
                {
                    **store.provenance("skillcorner", meta_path, p["id"]),
                    "match_id": mid,
                    "match_date": meta["date_time"][:10],
                    "player_id": str(p["id"]),
                    "player_name": p["short_name"],
                    "team_id": str(p["team_id"]),
                    "date_of_birth": p.get("birthday"),
                    **normalize_position(role.get("name"), "skillcorner", role.get("id")),
                    "position_basis": "provider_match_role",
                    "minutes_played": ((p.get("playing_time") or {}).get("total") or {}).get(
                        "minutes_played"
                    ),
                }
            )
        store.save_table(
            pd.DataFrame(players), f"tracking/skillcorner/{mid}_players.parquet", [meta_path]
        )
        for kind in ["dynamic_events", "phases_of_play"]:
            path = meta_path.parent / f"{mid}_{kind}.csv"
            frame = pd.read_csv(path, low_memory=False)
            prov = store.provenance("skillcorner", path, "")
            for key, value in prov.items():
                frame[key] = frame.index.astype(str) if key == "source_record_id" else value
            store.save_table(frame, f"tracking/skillcorner/{mid}_{kind}.parquet", [path])
        path = meta_path.parent / f"{mid}_tracking_extrapolated.jsonl"
        prov = store.provenance("skillcorner", path, "")

        def batches():
            batch = []
            with path.open(encoding="utf-8") as stream:
                for line_index, line in enumerate(stream):
                    frame = json.loads(line)
                    for player in frame["player_data"]:
                        if player.get("is_detected") is not True:
                            diagnostics["excluded_extrapolated_player_observations"] += 1
                            continue
                        diagnostics["detected_player_observations"] += 1
                        batch.append(
                            {
                                **prov,
                                "source_record_id": f"line:{line_index + 1}/player:{player['player_id']}",
                                "match_id": mid,
                                "frame": frame["frame"],
                                "period": frame["period"],
                                "timestamp": frame["timestamp"],
                                "player_id": str(player["player_id"]),
                                "raw_x": player["x"],
                                "raw_y": player["y"],
                                "coordinate_unit": "metres_centre_origin",
                                "is_detected": True,
                            }
                        )
                    if len(batch) >= 50000:
                        yield pd.DataFrame(batch)
                        batch = []
            if batch:
                yield pd.DataFrame(batch)

        save_batches(
            store,
            batches(),
            f"tracking/skillcorner/{mid}_player_tracking.parquet",
            [path, meta_path],
        )
    write_json(store.root / "outputs/reports/skillcorner_tracking.json", diagnostics)
    return "processed"
