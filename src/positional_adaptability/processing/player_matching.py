"""Conservative candidate review. Namespace all identities; do not auto-merge names."""

import json
import unicodedata

import pandas as pd


def normalized_name(name):
    return " ".join(unicodedata.normalize("NFKC", str(name)).casefold().split())


def build_identity_map(store):
    frames, inputs = [], []
    for source in ["statsbomb", "wyscout", "transfermarkt"]:
        path = store.root / f"data/processed/{source}/players.parquet"
        if not path.exists():
            continue
        players = pd.read_parquet(path)
        frame = players[
            [
                "source",
                "player_id",
                "player_name",
                "source_file",
                "source_record_id",
                "ingestion_timestamp",
                "transformation_version",
            ]
        ].copy()
        frame["date_of_birth"] = (
            players.get("date_of_birth", pd.Series(None, index=players.index))
            .astype("string")
            .str[:10]
        )
        frame["normalized_full_name"] = players.get("full_name", players.player_name).map(
            normalized_name
        )
        frames.append(frame)
        inputs += [
            store.root / key for key, entry in store.entries.items() if entry["source"] == source
        ]
    identities = pd.concat(frames, ignore_index=True).drop_duplicates(["source", "player_id"])
    identities = identities.rename(
        columns={"player_id": "source_player_id", "player_name": "source_player_name"}
    )
    identities["canonical_player_id"] = identities.source + ":" + identities.source_player_id
    identities["matched_to"] = None
    identities["match_method"] = "source_namespace_only"
    identities["confidence"] = None
    identities["manually_verified"] = False
    candidates = []
    # Even exact name + DOB is emitted for review in this first release. No silent cross-source join.
    for name, group in identities.groupby("normalized_full_name"):
        if group.source.nunique() < 2:
            continue
        candidates.append(
            {
                "normalized_name": name,
                "candidate_ids": json.dumps(group.canonical_player_id.tolist()),
                "source_names": json.dumps(group.source_player_name.tolist()),
                "dates_of_birth": json.dumps(
                    group.date_of_birth.astype(object)
                    .where(group.date_of_birth.notna(), None)
                    .tolist()
                ),
                "status": "unresolved",
                "reason": "Cross-source identity requires verified external ID or manual review",
            }
        )
    store.save_table(identities, "research/player_identity_map.parquet", inputs)
    destination = store.root / "outputs/reports/unresolved_player_matches.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        candidates,
        columns=[
            "normalized_name",
            "candidate_ids",
            "source_names",
            "dates_of_birth",
            "status",
            "reason",
        ],
    ).to_csv(destination, index=False)
    return {
        "identities": len(identities),
        "candidate_groups": len(candidates),
        "accepted_cross_source_matches": 0,
    }
