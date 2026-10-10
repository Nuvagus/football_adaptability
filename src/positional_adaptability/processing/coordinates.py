"""Linear unit conversion only. No clipping, imputation, pitch-size assumptions or rotation."""


def coordinate_fields(start, end, source):
    scales = {"statsbomb": (120, 80), "wyscout": (100, 100), "metrica": (1, 1)}
    if source not in scales:
        raise ValueError(f"Unsupported coordinate system: {source}")
    width, height = scales[source]
    start = start or []
    end = end or []
    values = [
        start[0] if len(start) > 0 else None,
        start[1] if len(start) > 1 else None,
        end[0] if len(end) > 0 else None,
        end[1] if len(end) > 1 else None,
    ]
    result = {}
    for key, value, scale in zip(["x", "y", "end_x", "end_y"], values, [width, height] * 2):
        result["raw_" + key] = value
        result[key] = None if value is None else value / scale * 100
    return result
