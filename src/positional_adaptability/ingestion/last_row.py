"""Reference only: explicitly prohibited from research tables."""

from positional_adaptability.core import load_config


def download(store):
    cfg = load_config("pipeline", store.root)["last_row"]
    base = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['revision']}"
    store.download("last_row", f"{base}/README.md", "README.md")
    if cfg["download_observations"]:
        store.download(
            "last_row", f"{base}/datasets/positional_data/liverpool_2019.csv", "liverpool_2019.csv"
        )
    return "excluded_research_reference_only"


def normalize(store):
    return "excluded_research"
