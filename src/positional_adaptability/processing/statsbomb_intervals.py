"""Reconstruct intervals from ordered, observed lifecycle/tactical events.

Some upstream lineup intervals run backwards across periods. Those are retained in
an audit table, never used as a minutes denominator. No position is inferred from
a player's generic profile or assumed from the player they replace.
"""

from positional_adaptability.processing.minutes import clock_seconds, event_elapsed
from positional_adaptability.processing.positions import normalize_position


def reconstruct(events, lineups, lengths, context, store, event_file, teams):
    active, suspended, rows = {}, {}, []
    substitutions = {}
    for team in lineups:
        for player in team["lineup"]:
            for position in player["positions"]:
                if position["start_reason"].startswith("Substitution - On"):
                    substitutions[
                        (
                            str(player["player_id"]),
                            position["from_period"],
                            int(clock_seconds(position["from"])),
                        )
                    ] = {"id": position["position_id"], "name": position["position"]}

    def close(key, time, reason):
        previous = active.pop(key, None)
        if previous is None:
            return
        start = previous.pop("_start")
        previous.update(
            position_start_minute=start / 60,
            position_end_minute=time / 60,
            minutes_played=(time - start) / 60,
            end_reason=reason,
        )
        if time < start:
            raise ValueError("Chronological interval construction failed")
        rows.append(previous)

    def begin(key, player, position, event, time, reason, started=False):
        tid, pid = key
        active[key] = {
            **context,
            **store.provenance("statsbomb", event_file, event["id"]),
            **normalize_position(position.get("name"), "statsbomb", position.get("id")),
            "team_id": tid,
            "team": teams[tid],
            "team_name": teams[tid],
            "opponent": next(name for identifier, name in teams.items() if identifier != tid),
            "player_id": pid,
            "player_name": player["name"],
            "started": started,
            "_start": time,
            "start_reason": reason,
            "match_duration_minutes": sum(lengths.values()) / 60,
            "position_basis": "observed_match_interval",
            "minutes_basis": "chronological_events_observed_period_ends",
        }

    ordered = sorted(
        (e for e in events if e["period"] in lengths),
        key=lambda e: (e["period"], event_elapsed(e, lengths), e["index"]),
    )
    for event in ordered:
        time, kind = event_elapsed(event, lengths), event["type"]["name"]
        tid = str(event["team"]["id"])
        player = event.get("player")
        key = (tid, str(player["id"])) if player else None
        if kind == "Starting XI":
            for item in event["tactics"]["lineup"]:
                pkey = (tid, str(item["player"]["id"]))
                if pkey in active:
                    raise ValueError("Duplicate Starting XI player")
                begin(pkey, item["player"], item["position"], event, time, kind, True)
        elif kind == "Tactical Shift":
            for item in event["tactics"]["lineup"]:
                pkey = (tid, str(item["player"]["id"]))
                if pkey in active and active[pkey]["source_position_id"] != str(
                    item["position"]["id"]
                ):
                    close(pkey, time, kind)
                    begin(pkey, item["player"], item["position"], event, time, kind)
        else:
            # Event-specific position is direct evidence of a role at this timestamp.
            if (
                key in active
                and "position" in event
                and active[key]["source_position_id"] != str(event["position"]["id"])
            ):
                close(key, time, "Observed event position change")
                begin(key, player, event["position"], event, time, "Observed event position change")
            if kind == "Substitution":
                close(key, time, kind)
                replacement = event["substitution"]["replacement"]
                rkey = (tid, str(replacement["id"]))
                position = substitutions.get(
                    (
                        rkey[1],
                        event["period"],
                        event.get("minute", -1) * 60 + event.get("second", -1),
                    ),
                    {},
                )
                begin(rkey, replacement, position, event, time, "Substitution - On")
            elif kind == "Player Off":
                if key in active:
                    suspended[key] = player
                    close(key, time, kind)
            elif kind == "Player On" and key in suspended:
                begin(key, player, event.get("position", {}), event, time, kind)
                suspended.pop(key)
            card = event.get("foul_committed", {}).get("card", {}).get("name")
            card = card or event.get("bad_behaviour", {}).get("card", {}).get("name")
            if card in {"Red Card", "Second Yellow"}:
                close(key, time, card)
                suspended.pop(key, None)
    for key in list(active):
        close(key, sum(lengths.values()), "Final Whistle")
    return rows
