"""Conservative event metrics. Units and provider-specific definitions are documented."""

import numpy as np

COUNTS = [
    "passes",
    "completed_passes",
    "forward_passes",
    "backward_passes",
    "lateral_passes",
    "long_passes",
    "crosses",
    "key_passes",
    "passes_into_final_third",
    "passes_into_penalty_area",
    "carries",
    "dribbles",
    "successful_dribbles",
    "shots",
    "shots_on_target",
    "goals",
    "events_in_final_third",
    "events_in_penalty_area",
    "tackles",
    "interceptions",
    "pressures",
    "blocks",
    "clearances",
    "defensive_duels",
    "aerial_duels",
    "ball_recoveries",
]
CONTINUOUS = [
    "carry_distance",
    "xg",
    "average_pass_length",
    "average_x",
    "average_y",
    "median_x",
    "median_y",
    "x_std",
    "y_std",
    "average_pass_origin_x",
    "average_pass_origin_y",
    "average_pass_destination_x",
    "average_pass_destination_y",
    "pass_completion_pct",
]
UNSUPPORTED_WYSCOUT = {"carries", "carry_distance", "xg", "pressures", "blocks", "ball_recoveries"}


def feature_availability(source):
    return {
        name: source == "statsbomb" or name not in UNSUPPORTED_WYSCOUT
        for name in COUNTS + CONTINUOUS
    }


def in_box(x, y):
    # Operational normalized zone, NOT inferred actual pitch dimensions.
    return x.ge(83) & y.between(21, 79)


def compute(events, source):
    e = events[events.period.le(4)].copy()
    available = feature_availability(source)
    result = {name: (0 if available[name] else np.nan) for name in COUNTS}
    result.update({name: np.nan for name in CONTINUOUS})
    valid_start = e.x.between(0, 100) & e.y.between(0, 100)
    valid_end = e.end_x.between(0, 100) & e.end_y.between(0, 100)
    passes = e[e.event_type.eq("Pass")]
    p = e[e.event_type.eq("Pass") & valid_start & valid_end]
    delta = p.end_x - p.x
    result.update(
        passes=len(passes),
        completed_passes=int(passes.pass_completed.eq(True).sum()),
        forward_passes=int(delta.gt(1).sum()),
        backward_passes=int(delta.lt(-1).sum()),
        lateral_passes=int(delta.between(-1, 1).sum()),
        crosses=int(passes.is_cross.eq(True).sum()),
        passes_into_final_third=int((p.x.lt(200 / 3) & p.end_x.ge(200 / 3)).sum()),
        passes_into_penalty_area=int((~in_box(p.x, p.y) & in_box(p.end_x, p.end_y)).sum()),
        average_pass_length=np.hypot(p.end_x - p.x, p.end_y - p.y).mean(),
        long_passes=int(np.hypot(p.end_x - p.x, p.end_y - p.y).ge(30).sum()),
    )
    # Coordinate-dependent counts are unknown if any candidate pass has unavailable coordinates.
    if len(p) != len(passes):
        for name in [
            "forward_passes",
            "backward_passes",
            "lateral_passes",
            "long_passes",
            "passes_into_final_third",
            "passes_into_penalty_area",
        ]:
            result[name] = np.nan
    if len(passes) and passes.pass_completed.isna().any():
        result["completed_passes"] = np.nan
    result["pass_completion_pct"] = (
        result["completed_passes"] / len(passes) * 100 if len(passes) else np.nan
    )
    shots = e[e.event_type.eq("Shot")]
    result.update(
        shots=len(shots),
        shots_on_target=int(shots.outcome.isin(["Goal", "Saved", "Saved to Post"]).sum()),
        goals=int(shots.outcome.eq("Goal").sum()),
    )
    located = e[valid_start]
    result.update(
        events_in_final_third=int(located.x.ge(200 / 3).sum()),
        events_in_penalty_area=int(in_box(located.x, located.y).sum()),
    )
    for axis in ["x", "y"]:
        result[f"average_{axis}"] = located[axis].mean()
        result[f"median_{axis}"] = located[axis].median()
        result[f"{axis}_std"] = located[axis].std(ddof=0) if len(located) else np.nan
        result[f"average_pass_origin_{axis}"] = p[axis].mean()
        result[f"average_pass_destination_{axis}"] = p[f"end_{axis}"].mean()
    result["located_events"] = len(located)
    result["coordinate_complete_passes"] = len(p)
    if source == "statsbomb":
        carries = e[e.event_type.eq("Carry")]
        result.update(
            key_passes=int(passes.is_key_pass.eq(True).sum()),
            carries=len(carries),
            carry_distance=np.hypot(carries.end_x - carries.x, carries.end_y - carries.y).sum()
            if carries[["x", "y", "end_x", "end_y"]].notna().all().all()
            else np.nan,
            dribbles=int(e.event_type.eq("Dribble").sum()),
            successful_dribbles=int((e.event_type.eq("Dribble") & e.outcome.eq("Complete")).sum()),
            xg=shots.xg.sum() if shots.xg.notna().all() else np.nan,
            tackles=int((e.event_type.eq("Duel") & e.event_subtype.eq("Tackle")).sum()),
            interceptions=int(e.event_type.eq("Interception").sum()),
            pressures=int(e.event_type.eq("Pressure").sum()),
            blocks=int(e.event_type.eq("Block").sum()),
            clearances=int(e.event_type.eq("Clearance").sum()),
            defensive_duels=int((e.event_type.eq("Duel") & e.event_subtype.eq("Tackle")).sum()),
            aerial_duels=int((e.event_type.eq("Duel") & e.event_subtype.eq("Aerial Lost")).sum()),
            ball_recoveries=int(e.event_type.eq("Ball Recovery").sum()),
        )
    elif source == "wyscout":
        result.update(
            key_passes=int(passes.is_key_pass.eq(True).sum()),
            dribbles=int(e.is_take_on.eq(True).sum()),
            successful_dribbles=int((e.is_take_on.eq(True) & e.outcome.eq("Won")).sum()),
            tackles=int(e.is_sliding_tackle.eq(True).sum()),
            interceptions=int(e.is_interception.eq(True).sum()),
            clearances=int(e.event_subtype.eq("Clearance").sum()),
            defensive_duels=int(e.event_subtype.eq("Ground defending duel").sum()),
            aerial_duels=int(e.event_subtype.eq("Air duel").sum()),
        )
    return result
