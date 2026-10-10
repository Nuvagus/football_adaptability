"""Published CSV snapshot; never scrape Transfermarkt pages."""

import pandas as pd

from positional_adaptability.core import load_config
from positional_adaptability.processing.positions import normalize_position


def download(store):
    cfg = load_config("pipeline", store.root)["transfermarkt"]
    for table in cfg["tables"]:
        store.download("transfermarkt", f"{cfg['base_url']}/{table}.csv.gz", f"{table}.csv.gz")
    base = "https://raw.githubusercontent.com/dcaribou/transfermarkt-datasets/e44f186d6f06dd8452aaf54c7921ba66c961f637"
    for name in ["README.md", "LICENSE"]:
        store.download("transfermarkt", f"{base}/{name}", name)
    return "downloaded"


def annotate(store, frame, path, id_column):
    provenance = store.provenance("transfermarkt", path, "")
    for key, value in provenance.items():
        frame[key] = frame[id_column].astype(str) if key == "source_record_id" else value
    return frame


def normalize(store):
    root = store.root / "data/raw/transfermarkt"
    cfg = load_config("pipeline", store.root)["transfermarkt"]
    players_path = root / "players.csv.gz"
    players = pd.read_csv(players_path, dtype={"player_id": str})
    mapping = pd.DataFrame(
        [
            normalize_position(label if pd.notna(label) else None, "transfermarkt")
            for label in players.sub_position
        ]
    )
    players = pd.concat(
        [players.rename(columns={"name": "player_name"}), mapping.drop(columns="source")], axis=1
    )
    players["position_basis"] = "generic_profile"
    annotate(store, players, players_path, "player_id")
    store.save_table(players, "transfermarkt/players.parquet", [players_path])
    games_path = root / "games.csv.gz"
    games = pd.read_csv(games_path, dtype={"game_id": str})
    games = games[games.season.eq(cfg["history_season"])].copy()
    annotate(store, games, games_path, "game_id")
    store.save_table(games, "transfermarkt/games.parquet", [games_path])
    ids = set(games.game_id)
    native = {}
    for table, id_column in [("appearances", "appearance_id"), ("game_lineups", "game_lineups_id")]:
        path = root / f"{table}.csv.gz"
        chunks = [
            c[c.game_id.isin(ids)]
            for c in pd.read_csv(
                path,
                chunksize=100000,
                dtype={"game_id": str, "player_id": str, "number": str},
                low_memory=False,
            )
        ]
        frame = pd.concat(chunks, ignore_index=True)
        annotate(store, frame, path, id_column)
        native[table] = frame
        store.save_table(frame, f"transfermarkt/{table}.parquet", [path, games_path])
    appearances, lineups = native["appearances"], native["game_lineups"]
    if lineups.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Ambiguous Transfermarkt lineup keys; cannot safely join")
    history = appearances.merge(
        lineups[["game_id", "player_id", "position", "type", "game_lineups_id"]],
        on=["game_id", "player_id"],
        how="left",
        validate="one_to_one",
    )
    mapping = pd.DataFrame(
        [
            normalize_position(label if pd.notna(label) else None, "transfermarkt")
            for label in history.position
        ]
    )
    history = pd.concat([history.reset_index(drop=True), mapping.drop(columns="source")], axis=1)
    history["started"] = history["type"].eq("starting_lineup")
    history["position_basis"] = history["started"].map(
        {
            True: "reported_starting_position_not_interval",
            False: "bench_or_missing_label_not_observed_position",
        }
    )
    history = history.rename(
        columns={"game_id": "match_id", "date": "match_date", "player_club_id": "team_id"}
    )
    history["position_start_minute"] = None
    history["position_end_minute"] = None
    history["minutes_basis"] = "provider_reported_appearance_minutes_not_position_minutes"
    store.save_table(
        history,
        "transfermarkt/player_match_positions.parquet",
        [root / "appearances.csv.gz", root / "game_lineups.csv.gz", games_path],
    )
    for table, id_column in [("competitions", "competition_id"), ("clubs", "club_id")]:
        path = root / f"{table}.csv.gz"
        frame = annotate(store, pd.read_csv(path), path, id_column)
        store.save_table(frame, f"transfermarkt/{table}.parquet", [path])
    return "processed"
