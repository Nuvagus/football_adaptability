"""Public figshare release only. Broad profile roles are not match-specific labels."""

import hashlib
import json
import zipfile

import pandas as pd

from positional_adaptability.core import load_config, read_json
from positional_adaptability.processing.coordinates import coordinate_fields
from positional_adaptability.processing.positions import normalize_position

ARTICLES = [7765196, 7765310, 7765316, 7770599, 7770422, 11743818, 11743836]


def download(store):
    store.download(
        "wyscout",
        "https://api.figshare.com/v2/collections/4415000/articles?page_size=100",
        "collection.json",
    )
    for article_id in ARTICLES:
        article = store.json(
            "wyscout",
            f"https://api.figshare.com/v2/articles/{article_id}",
            f"metadata/{article_id}.json",
        )
        for file in article["files"]:
            path = store.download("wyscout", file["download_url"], file["name"])
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "md5").hexdigest()
            if checksum != file["computed_md5"]:
                raise ValueError(f"figshare checksum mismatch: {path}")
    return "downloaded"


def archive_json(path, subset):
    with zipfile.ZipFile(path) as archive:
        matches = [
            name
            for name in archive.namelist()
            if name.endswith(f"{subset}.json") and not name.startswith("__MACOSX")
        ]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous archive member for {subset}: {matches}")
        return json.loads(archive.read(matches[0]).decode("utf-8")), matches[0]


def normalize(store):
    root = store.root / "data/raw/wyscout"
    subset = load_config("pipeline", store.root)["wyscout"]["subset"]
    events, event_member = archive_json(root / "events.zip", subset)
    matches, match_member = archive_json(root / "matches.zip", subset)
    players = {p["wyId"]: p for p in read_json(root / "players.json")}
    teams = {t["wyId"]: t for t in read_json(root / "teams.json")}
    competitions = {c["wyId"]: c for c in read_json(root / "competitions.json")}
    rows, positions, match_rows = [], [], []
    contexts = {}
    periods = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}
    for match in matches:
        mid = match["wyId"]
        context = {
            "competition_id": str(match["competitionId"]),
            "competition": competitions[match["competitionId"]]["name"],
            "season_id": str(match["seasonId"]),
            "season": str(match["seasonId"]),
            "match_id": str(mid),
            "match_date": match["dateutc"][:10],
        }
        contexts[mid] = context
        match_rows.append(
            {
                **context,
                **store.provenance("wyscout", root / "matches.zip", f"{match_member}#{mid}"),
                "match_duration_minutes": None,
                "raw_payload_json": json.dumps(match),
            }
        )
        for tid, team in match["teamsData"].items():
            tid = int(tid)
            formation = team["formation"]
            subs = formation.get("substitutions") or []
            if not isinstance(subs, list):
                subs = []
            starters = {p["playerId"] for p in formation["lineup"]}
            participants = starters | {s["playerIn"] for s in subs}
            # Keep event-observed participants if match formation metadata is incomplete.
            participants |= {
                e["playerId"]
                for e in events
                if e["matchId"] == mid and e["teamId"] == tid and e["playerId"] != 0
            }
            opponent = next(int(k) for k in match["teamsData"] if int(k) != tid)
            for pid in sorted(participants):
                player = players.get(pid, {})
                role = player.get("role", {})
                positions.append(
                    {
                        **context,
                        **store.provenance(
                            "wyscout",
                            root / "matches.zip",
                            f"{match_member}#{mid}/teamsData/{tid}/player/{pid}",
                        ),
                        **normalize_position(role.get("name"), "wyscout", role.get("code2")),
                        "team_id": str(tid),
                        "team": teams.get(tid, {}).get("name"),
                        "team_name": teams.get(tid, {}).get("name"),
                        "opponent": teams.get(opponent, {}).get("name"),
                        "player_id": str(pid),
                        "player_name": player.get("shortName"),
                        "started": pid in starters,
                        "minutes_played": None,
                        "match_duration_minutes": None,
                        "position_start_minute": None,
                        "position_end_minute": None,
                        "position_basis": "generic_profile_role_not_match_position",
                        "minutes_basis": "unavailable_exact_period_ends",
                        "reported_substitution_in_minute": next(
                            (s["minute"] for s in subs if s["playerIn"] == pid), None
                        ),
                        "reported_substitution_out_minute": next(
                            (s["minute"] for s in subs if s["playerOut"] == pid), None
                        ),
                    }
                )
    for event in events:
        tags = {t["id"] for t in event["tags"]}
        kind, subtype = event["eventName"], event["subEventName"]
        canonical = (
            "Shot"
            if kind == "Shot" or subtype in {"Free kick shot", "Penalty"}
            else "Pass"
            if kind == "Pass"
            or subtype in {"Free kick cross", "Free Kick", "Corner", "Goal kick", "Throw in"}
            else kind
        )
        is_pass = canonical == "Pass"
        # Accurate/inaccurate are provider tags; absent tags remain missing.
        outcome = "Complete" if 1801 in tags else "Incomplete" if 1802 in tags else None
        if kind == "Duel":
            outcome = (
                "Won"
                if 703 in tags
                else "Lost"
                if 701 in tags
                else "Neutral"
                if 702 in tags
                else None
            )
        if canonical == "Shot":
            outcome = (
                "Goal"
                if 101 in tags
                else "Saved"
                if any(t in tags for t in range(1201, 1210))
                else "Off Target"
                if any(t in tags for t in range(1210, 1224))
                else "Blocked"
                if 2101 in tags
                else None
            )
        locs = event["positions"]
        start = [locs[0]["x"], locs[0]["y"]] if locs else None
        end = [locs[1]["x"], locs[1]["y"]] if len(locs) > 1 and is_pass else None
        pid = event["playerId"]
        rows.append(
            {
                **contexts[event["matchId"]],
                **store.provenance("wyscout", root / "events.zip", f"{event_member}#{event['id']}"),
                "raw_event_id": str(event["id"]),
                "period": periods[event["matchPeriod"]],
                "timestamp": str(event["eventSec"]),
                "minute": None,
                "second": None,
                "elapsed_seconds": None,
                "team_id": str(event["teamId"]),
                "team_name": teams.get(event["teamId"], {}).get("name"),
                "player_id": str(pid) if pid != 0 else None,
                "player_name": players.get(pid, {}).get("shortName"),
                "event_type": canonical,
                "event_subtype": subtype,
                "source_event_type": kind,
                "outcome": outcome,
                "possession_id": None,
                "under_pressure": None,
                "body_part": "Head/body"
                if 403 in tags
                else "Left foot"
                if 401 in tags
                else "Right foot"
                if 402 in tags
                else None,
                "play_pattern": None,
                "source_position": None,
                "source_position_id": None,
                "normalized_position": "UNKNOWN",
                **coordinate_fields(start, end, "wyscout"),
                "pass_completed": (True if 1801 in tags else False if 1802 in tags else None)
                if is_pass
                else None,
                "is_cross": subtype in {"Cross", "Free kick cross"} if is_pass else None,
                "is_key_pass": 302 in tags if is_pass else None,
                "pass_length_yards": None,
                "xg": None,
                "is_interception": 1401 in tags,
                "is_sliding_tackle": 1601 in tags,
                "is_take_on": bool(tags & {503, 504}),
                "raw_payload_json": json.dumps(event),
            }
        )
    inputs = list(root.glob("*.json")) + list(root.glob("*.zip"))
    for name, records in [
        ("events_normalized", rows),
        ("player_match_positions", positions),
        ("matches", match_rows),
    ]:
        store.save_table(pd.DataFrame(records), f"wyscout/{name}.parquet", inputs)
    metadata = [
        {
            **store.provenance("wyscout", root / "players.json", p["wyId"]),
            "player_id": str(p["wyId"]),
            "player_name": p.get("shortName"),
            "full_name": f"{p.get('firstName', '')} {p.get('lastName', '')}".strip(),
            "date_of_birth": p.get("birthDate"),
            "nationality": p.get("passportArea", {}).get("name"),
            **normalize_position(
                p.get("role", {}).get("name"), "wyscout", p.get("role", {}).get("code2")
            ),
        }
        for p in players.values()
    ]
    store.save_table(pd.DataFrame(metadata), "wyscout/players.parquet", [root / "players.json"])
    return "processed"
