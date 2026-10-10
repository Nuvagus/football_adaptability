"""Elapsed playing time includes observed stoppage time, excludes breaks/shootouts."""

import math

NOMINAL_START = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60}


def clock_seconds(value):
    parts = [float(x) for x in value.split(":")]
    return sum(x * 60**i for i, x in enumerate(reversed(parts)))


def period_lengths(events):
    result = {}
    periods = {e["period"] for e in events if e["period"] in NOMINAL_START}
    for period in periods:
        ends = [
            clock_seconds(e["timestamp"])
            for e in events
            if e["period"] == period and e["type"]["name"] == "Half End"
        ]
        if not ends:
            raise ValueError(
                f"No observed Half End for period {period}; cannot infer exact duration"
            )
        result[period] = max(ends)
    return result


def event_elapsed(event, lengths):
    period = event["period"]
    if period not in lengths:
        return None
    return sum(v for k, v in lengths.items() if k < period) + clock_seconds(event["timestamp"])


def lineup_elapsed(clock, period, lengths):
    if clock is None or period is None:
        return None
    if period not in lengths:
        return None
    return (
        sum(v for k, v in lengths.items() if k < period)
        + clock_seconds(clock)
        - NOMINAL_START[period]
    )


def valid_minutes(value, duration, tolerance=0.05):
    return (
        value is not None and math.isfinite(value) and -tolerance <= value <= duration + tolerance
    )


def per90(value, minutes):
    if value is None or minutes is None or not math.isfinite(minutes) or minutes <= 0:
        return float("nan")
    return value / minutes * 90
