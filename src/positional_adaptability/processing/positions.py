from functools import lru_cache

from positional_adaptability.core import load_config


@lru_cache(maxsize=1)
def taxonomy():
    cfg = load_config("positions")
    lookup = {label.casefold(): key for key, labels in cfg["labels"].items() for label in labels}
    return cfg, lookup


def normalize_position(label, source, source_position_id=None):
    cfg, lookup = taxonomy()
    key = str(label).strip().casefold() if label is not None else ""
    normalized = lookup.get(key, "UNKNOWN")
    side = "UNKNOWN" if normalized == "UNKNOWN" else "centre"
    for candidate, aliases in cfg["side_aliases"].items():
        if key.startswith(candidate) or key in [x.casefold() for x in aliases]:
            side = candidate
    return {
        "source": source,
        "source_position": label,
        "source_position_id": str(source_position_id) if source_position_id is not None else None,
        "normalized_position": normalized,
        "position_group": cfg["groups"][normalized],
        "position_side": side,
    }
