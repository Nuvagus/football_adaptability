"""StatsBomb official open JSON ingestion and match-specific normalization."""

import json

import pandas as pd

from positional_adaptability.core import load_config, read_json
from positional_adaptability.processing.coordinates import coordinate_fields
from positional_adaptability.processing.minutes import event_elapsed, lineup_elapsed, period_lengths
from positional_adaptability.processing.positions import normalize_position
from positional_adaptability.processing.statsbomb_intervals import reconstruct


def download(store):
    cfg = load_config("pipeline", store.root)["statsbomb"]
    base = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['revision']}"
    for name in ["README.md", "LICENSE.pdf"]:
        store.download("statsbomb", f"{base}/{name}", name)
    store.download(
        "statsbomb",
        f"{base}/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png",
        "statsbomb-logo.png",
    )
    store.download("statsbomb", f"{base}/data/competitions.json", "competitions.json")
    count = 0
    for competition, season in cfg["competition_seasons"]:
        matches = store.json(
            "statsbomb",
            f"{base}/data/matches/{competition}/{season}.json",
            f"matches/{competition}/{season}.json",
        )
        matches = sorted(matches, key=lambda m: (m["match_date"], m["match_id"]))
        if cfg["max_matches"] is not None:
            matches = matches[: cfg["max_matches"]]
        for match in matches:
            for kind in ["events", "lineups"]:
                rel = f"{kind}/{match['match_id']}.json"
                store.download("statsbomb", f"{base}/data/{rel}", rel)
            if (
                match.get("match_status_360") == "available"
                and count < cfg["three_sixty_max_matches"]
            ):
                rel = f"three-sixty/{match['match_id']}.json"
                store.download("statsbomb", f"{base}/data/{rel}", rel)
                count += 1
    return "downloaded"


def normalize(store):
    root = store.root / "data/raw/statsbomb"
    cfg = load_config("pipeline", store.root)["statsbomb"]
    event_rows, position_rows, match_rows, players, inputs = [], [], [], [], []
    audit_rows = []
    for competition, season in cfg["competition_seasons"]:
        match_file = root / f"matches/{competition}/{season}.json"
        inputs.append(match_file)
        matches = sorted(read_json(match_file), key=lambda m: (m["match_date"], m["match_id"]))
        if cfg["max_matches"] is not None:
            matches = matches[: cfg["max_matches"]]
        for match in matches:
            mid = str(match["match_id"])
            ep, lp = root / f"events/{mid}.json", root / f"lineups/{mid}.json"
            inputs.extend([ep, lp])
            events, lineups = read_json(ep), read_json(lp)
            lengths = period_lengths(events)
            duration = sum(lengths.values()) / 60
            context = {
                "competition_id": str(competition),
                "season_id": str(season),
                "match_id": mid,
                "competition": match["competition"]["competition_name"],
                "season": match["season"]["season_name"],
                "match_date": match["match_date"],
            }
            teams = {
                str(match[k][k + "_id"]): match[k][k + "_name"] for k in ["home_team", "away_team"]
            }
            match_rows.append(
                {
                    **context,
                    **store.provenance("statsbomb", match_file, mid),
                    "match_duration_minutes": duration,
                    "period_lengths_json": json.dumps(lengths),
                    "home_team": match["home_team"]["home_team_name"],
                    "away_team": match["away_team"]["away_team_name"],
                }
            )
            # Lineup interval endpoints explicitly record substitutions, tactical shifts and dismissals.
            for team in lineups:
                tid = str(team["team_id"])
                for player in team["lineup"]:
                    pid = str(player["player_id"])
                    players.append(
                        {
                            **store.provenance("statsbomb", lp, f"{tid}/{pid}"),
                            "player_id": pid,
                            "player_name": player["player_name"],
                            "nationality": player.get("country", {}).get("name"),
                            "date_of_birth": None,
                        }
                    )
                    for index, position in enumerate(player["positions"]):
                        start = lineup_elapsed(position["from"], position["from_period"], lengths)
                        if position["end_reason"] == "Final Whistle" and position["to"] is None:
                            end = sum(lengths.values())
                        else:
                            end = lineup_elapsed(position["to"], position["to_period"], lengths)
                        minutes = (
                            (end - start) / 60 if start is not None and end is not None else None
                        )
                        audit_rows.append(
                            {
                                **context,
                                **store.provenance(
                                    "statsbomb", lp, f"{tid}/{pid}/positions/{index}"
                                ),
                                **normalize_position(
                                    position["position"], "statsbomb", position["position_id"]
                                ),
                                "team_id": tid,
                                "team": team["team_name"],
                                "team_name": team["team_name"],
                                "opponent": next(name for key, name in teams.items() if key != tid),
                                "player_id": pid,
                                "player_name": player["player_name"],
                                "started": position["start_reason"] == "Starting XI",
                                "minutes_played": minutes,
                                "position_start_minute": start / 60 if start is not None else None,
                                "position_end_minute": end / 60 if end is not None else None,
                                "source_from": position["from"],
                                "source_to": position["to"],
                                "start_reason": position["start_reason"],
                                "end_reason": position["end_reason"],
                                "match_duration_minutes": duration,
                                "position_basis": "observed_match_interval",
                                "minutes_basis": "lineup_intervals_and_observed_period_ends",
                            }
                        )
            position_rows.extend(reconstruct(events, lineups, lengths, context, store, ep, teams))
            for event in events:
                kind = event["type"]["name"]
                payload_key = {"Ball Receipt*": "ball_receipt", "50/50": "50_50"}.get(
                    kind, kind.lower().replace(" ", "_")
                )
                detail = event.get(payload_key, {})
                outcome = detail.get("outcome", {}).get("name")
                pos = event.get("position", {})
                row = {
                    **context,
                    **store.provenance("statsbomb", ep, event["id"]),
                    "raw_event_id": event["id"],
                    "period": event["period"],
                    "timestamp": event["timestamp"],
                    "minute": event["minute"],
                    "second": event["second"],
                    "elapsed_seconds": event_elapsed(event, lengths),
                    "team_id": str(event["team"]["id"]),
                    "team_name": event["team"]["name"],
                    "player_id": str(event["player"]["id"]) if "player" in event else None,
                    "player_name": event.get("player", {}).get("name"),
                    "event_type": kind,
                    "event_subtype": detail.get("type", {}).get("name"),
                    "outcome": outcome,
                    "possession_id": event.get("possession"),
                    "under_pressure": event.get("under_pressure"),
                    "body_part": detail.get("body_part", {}).get("name"),
                    "play_pattern": event.get("play_pattern", {}).get("name"),
                    "source_position": pos.get("name"),
                    "source_position_id": str(pos["id"]) if pos else None,
                    "normalized_position": normalize_position(pos.get("name"), "statsbomb")[
                        "normalized_position"
                    ],
                    **coordinate_fields(
                        event.get("location"), detail.get("end_location"), "statsbomb"
                    ),
                    "pass_completed": outcome is None if kind == "Pass" else None,
                    "is_cross": bool(detail.get("cross", False)) if kind == "Pass" else None,
                    "is_key_pass": "shot_assist" in detail if kind == "Pass" else None,
                    "pass_length_yards": detail.get("length") if kind == "Pass" else None,
                    "xg": detail.get("statsbomb_xg") if kind == "Shot" else None,
                    "raw_payload_json": json.dumps(event, ensure_ascii=False),
                }
                event_rows.append(row)
    for name, rows in [
        ("events_normalized", event_rows),
        ("player_match_positions", position_rows),
        ("matches", match_rows),
        ("players", players),
        ("lineup_intervals_audit", audit_rows),
    ]:
        frame = pd.DataFrame(rows)
        if name == "players":
            frame = frame.drop_duplicates(["source", "player_id"])
        store.save_table(frame, f"statsbomb/{name}.parquet", inputs)
    for path in (root / "three-sixty").glob("*.json"):
        rows = [
            {
                **store.provenance("statsbomb", path, item["event_uuid"]),
                "match_id": path.stem,
                "raw_event_id": item["event_uuid"],
                "raw_payload_json": json.dumps(item),
            }
            for item in read_json(path)
        ]
        store.save_table(pd.DataFrame(rows), f"tracking/statsbomb360/{path.stem}.parquet", [path])
    return "processed"
