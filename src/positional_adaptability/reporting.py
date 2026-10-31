"""Generate auditable statistics from actual outputs; never hardcode dataset counts."""

import json

import duckdb
import matplotlib
import pandas as pd
import pyarrow.parquet as pq

from positional_adaptability.core import (
    VERSION,
    load_config,
    load_registry,
    read_json,
    sha256,
    utc_now,
    write_json,
)
from positional_adaptability.features.events import CONTINUOUS, COUNTS, feature_availability
from positional_adaptability.processing.positions import normalize_position
from positional_adaptability.validation.checks import (
    coordinate_diagnostics,
    duplicate_count,
    summarize_parquet,
    validate_primary,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def table(headers, rows):
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(escape(v) for v in row) + " |" for row in rows]
    )


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def position_inventory(store):
    counts = {}
    for path in sorted((store.root / "data/processed").rglob("*.parquet")):
        relative = path.relative_to(store.root / "data/processed").as_posix()
        if relative.startswith("research/") or "features" in path.name or "audit" in path.name:
            continue
        columns = pq.ParquetFile(path).schema_arrow.names
        position_column = (
            "source_position"
            if "source_position" in columns
            else "player_position"
            if "player_position" in columns
            else "position"
            if relative.startswith("transfermarkt/game_lineups")
            else None
        )
        if position_column is None or "source" not in columns:
            continue
        frame = pd.read_parquet(path, columns=["source", position_column])
        for (source, label), n in (
            frame.groupby(["source", position_column], dropna=False).size().items()
        ):
            label = str(label) if pd.notna(label) else None
            key = (source, label)
            counts.setdefault(key, {"count": 0, "tables": set()})
            counts[key]["count"] += int(n)
            counts[key]["tables"].add(relative)
    rows = []
    for (source, label), detail in sorted(
        counts.items(), key=lambda item: (item[0][0], str(item[0][1]))
    ):
        mapping = normalize_position(label, source)
        rows.append(
            {
                **mapping,
                "occurrences_across_tables": detail["count"],
                "tables": ", ".join(sorted(detail["tables"])),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(store.root / "outputs/reports/position_mapping.csv", index=False)
    text = "# Observed position mapping\n\nGenerated from normalized source tables, including native Transfermarkt lineups and SkillCorner dynamic-event labels. Counts overlap across tables; they are not player counts. Missing and broad labels remain UNKNOWN. This taxonomy does not turn a generic profile role into a match-specific observation.\n\n"
    text += table(
        ["Source", "Original label", "Normalized", "Group", "Side", "Occurrences"],
        [
            [
                r.source,
                r.source_position if r.source_position is not None else "(missing)",
                r.normalized_position,
                r.position_group,
                r.position_side,
                r.occurrences_across_tables,
            ]
            for r in frame.itertuples()
        ],
    )
    text += "\n\nFull per-table lineage: `outputs/reports/position_mapping.csv`. Unavailable manual sources have no inspected labels. GK is retained, with initial outfield-model eligibility disabled."
    write_text(store.root / "docs/POSITION_MAPPING.md", text)
    return frame


def plot_series(store, values, filename, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5))
    values.plot.bar(ax=ax, color="#347c9c")
    ax.set(title=title, ylabel=ylabel, xlabel="")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    logo = store.root / "data/raw/statsbomb/statsbomb-logo.png"
    if logo.exists():
        logo_ax = fig.add_axes((0.02, 0.005, 0.17, 0.09))
        logo_ax.imshow(plt.imread(logo))
        logo_ax.axis("off")
    fig.text(
        0.23,
        0.035,
        "Source: StatsBomb; Wyscout also included where stated. See source report.",
        fontsize=8,
    )
    fig.savefig(store.root / f"outputs/figures/{filename}.png", dpi=130)
    plt.close(fig)


def verify_event_lineage(store, source, events):
    """Verify every normalized event identifier against the immutable original source."""
    if source == "statsbomb":
        original = set()
        for source_file in events.source_file.unique():
            raw = read_json(store.root / source_file)
            original.update((str((store.root / source_file).stem), str(e["id"])) for e in raw)
    else:
        from positional_adaptability.ingestion.wyscout import archive_json

        raw, _ = archive_json(
            store.root / "data/raw/wyscout/events.zip", load_config("pipeline")["wyscout"]["subset"]
        )
        original = {(str(e["matchId"]), str(e["id"])) for e in raw}
    normalized = set(zip(events.match_id.astype(str), events.raw_event_id.astype(str)))
    if original != normalized:
        raise ValueError(f"Normalized event lineage does not match raw source: {source}")
    return len(normalized)


def generate_reports(store, statuses):
    root = store.root
    for folder in ["docs", "outputs/reports", "outputs/figures"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    registry = load_registry(root)
    features = pd.read_parquet(root / "data/processed/research/player_match_features.parquet")
    positions = pd.read_parquet(root / "data/processed/research/player_match_positions.parquet")
    history = pd.read_parquet(root / "data/processed/research/player_position_history.parquet")
    checks = validate_primary(features, positions)
    profiles = pd.read_parquet(root / "data/processed/research/player_position_profiles.parquet")
    if duplicate_count(profiles, ["source", "player_id", "normalized_position"]):
        raise ValueError("Duplicate player-position profiles")
    for row in features.itertuples():
        for source_file in json.loads(row.source_file):
            if (
                source_file not in store.entries
                or store.entries[source_file]["source"] != row.source
            ):
                raise ValueError("Research row has invalid raw-file lineage")
    # Recompute every raw checksum, including manually imported source files.
    for key, entry in store.entries.items():
        if sha256(root / key) != entry["sha256"]:
            raise ValueError(f"Raw source checksum mismatch: {key}")
    checks["raw_files_sha256_verified"] = len(store.entries)
    checks["sources"] = {}
    for source in features.source.unique():
        events = pd.read_parquet(root / f"data/processed/{source}/events_normalized.parquet")
        duplicates = duplicate_count(events, ["source", "match_id", "raw_event_id"])
        if duplicates:
            raise ValueError(f"Duplicate {source} events")
        checks["sources"][source] = {
            "event_rows": len(events),
            "duplicate_events": duplicates,
            "coordinate_out_of_range": coordinate_diagnostics(events),
            "raw_event_ids_verified": verify_event_lineage(store, source, events),
            "unknown_event_player": int(events.player_id.isna().sum()),
        }
        checks["sources"][source]["invalid_xg"] = int(
            (events.xg.notna() & ~events.xg.between(0, 1)).sum()
        )
        if checks["sources"][source]["invalid_xg"]:
            raise ValueError(f"Impossible xG in {source}")
        if source == "statsbomb":
            pm = pd.read_parquet(root / "data/processed/statsbomb/player_match_features.parquet")
            pp = pd.read_parquet(
                root / "data/processed/statsbomb/player_match_position_features.parquet"
            )
            differences = {
                name: int(pm[name].sum() - pp[name].sum())
                for name in ["passes", "shots", "goals", "carries", "interceptions"]
            }
            checks["sources"][source]["match_to_position_count_differences"] = differences
            if any(differences.values()):
                raise ValueError("Position allocation changed primary action totals")
    audit_path = root / "data/processed/statsbomb/lineup_intervals_audit.parquet"
    audit = pd.read_parquet(audit_path)
    checks["upstream_backwards_lineup_intervals"] = int(audit.minutes_played.lt(0).sum())
    checks["unknown_position_intervals"] = (
        positions.groupby("source")
        .normalized_position.apply(lambda x: int(x.eq("UNKNOWN").sum()))
        .to_dict()
    )
    checks["source_contamination"] = False
    checks["synthetic_research_rows"] = False
    checks["validation_timestamp"] = utc_now()
    checks["transformation_version"] = VERSION
    inventory = {
        p.relative_to(root / "data/processed").as_posix(): summarize_parquet(p)
        for p in sorted((root / "data/processed").rglob("*.parquet"))
    }
    write_json(root / "outputs/reports/dataset_inventory.json", inventory)
    all_missingness = {}
    with duckdb.connect() as con:
        for name, item in inventory.items():
            path = (root / "data/processed" / name).as_posix()
            expressions = [
                f'100.0 * (count(*) - count("{column.replace(chr(34), chr(34) * 2)}")) / nullif(count(*), 0)'
                for column in item["columns"]
            ]
            values = con.execute(
                "SELECT " + ",".join(expressions) + " FROM read_parquet(?)", [path]
            ).fetchone()
            all_missingness[name] = dict(zip(item["columns"], values))
    write_json(root / "outputs/reports/missingness_by_dataset.json", all_missingness)
    manifest = pd.read_csv(root / "data/processed/provenance_manifest.csv")
    manifest.to_csv(root / "outputs/reports/source_checksums.csv", index=False)
    write_json(root / "outputs/reports/data_quality.json", checks)
    features.isna().mean().mul(100).rename("missing_pct").to_csv(
        root / "outputs/reports/missingness.csv"
    )
    mapping = position_inventory(store)
    availability = {source: feature_availability(source) for source in features.source.unique()}
    write_json(root / "outputs/reports/features_by_source.json", availability)
    resolved_registry = {}
    for source, entry in registry.items():
        retrievals = [
            e["retrieval_timestamp"] for e in store.entries.values() if e["source"] == source
        ]
        resolved_registry[source] = {
            **entry,
            "retrieval_date": min(retrievals) if retrievals else None,
            "runtime_status": statuses.get(source, {}).get("status", "not_run"),
        }
    write_json(root / "outputs/reports/source_registry_snapshot.json", resolved_registry)
    summary = {}
    for source, group in features.groupby("source"):
        summary[source] = {
            "matches": group.match_id.nunique(),
            "players_with_appearances": group.player_id.nunique(),
            "player_match_observations": len(group),
            "eligible_for_model": int(group.eligible_for_model.sum()),
            "competitions": sorted(group.competition.dropna().unique().tolist()),
            "season_ids_or_names": sorted(group.season.dropna().unique().tolist()),
            "first_match": group.match_date.min(),
            "last_match": group.match_date.max(),
        }
    write_json(root / "outputs/reports/summary.json", summary)
    with duckdb.connect(str(root / "data/processed/research/analytics.duckdb")) as connection:
        for name in [
            "player_match_features",
            "player_position_profiles",
            "player_position_history",
        ]:
            path = (root / f"data/processed/research/{name}.parquet").as_posix().replace("'", "''")
            connection.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')"
            )
    plot_series(
        store,
        features.normalized_position.value_counts(),
        "position_distribution",
        "Dominant player-match position (all sources)",
        "Player-match records",
    )
    known = positions[positions.source.eq("statsbomb")]
    plot_series(
        store,
        known.groupby("normalized_position").minutes_played.sum(),
        "minutes_by_position",
        "Observed StatsBomb time by position",
        "Minutes, including stoppage time",
    )
    plot_series(
        store,
        known.groupby("normalized_position").player_id.nunique(),
        "players_by_position",
        "StatsBomb players observed at each position",
        "Source-local players (categories overlap)",
    )
    plot_series(
        store,
        history[history.source.eq("statsbomb")]
        .number_of_distinct_positions.value_counts()
        .sort_index(),
        "multi_position_distribution",
        "StatsBomb observed position counts",
        "Players",
    )
    plot_series(
        store,
        features.isna().mean().sort_values(ascending=False).head(20) * 100,
        "missingness",
        "Largest missing percentages in research table",
        "Missing (%)",
    )
    plot_series(
        store,
        features[features.source.eq("statsbomb")]
        .groupby(["competition", "season"])
        .match_id.nunique(),
        "statsbomb_competitions",
        "StatsBomb configured coverage",
        "Matches",
    )
    data_dictionary(store, features, availability)
    quality_text = "# Data quality report\n\nGenerated from real processed records. Validation fails on broken keys, missing provenance, impossible minutes, overlapping intervals, raw checksum changes and source contamination.\n\n"
    quality_text += table(
        ["Check", "Result"],
        [[k, v] for k, v in checks.items() if k not in {"missingness_pct", "sources"}],
    )
    quality_text += (
        "\n\n## Source event checks\n\n```json\n"
        + json.dumps(checks["sources"], indent=2)
        + "\n```\n\n"
    )
    quality_text += "Upstream backwards StatsBomb lineup intervals remain in `lineup_intervals_audit.parquet`. Canonical intervals instead follow chronological Starting XI, substitutions, dismissals, Player Off/On, tactical shifts and observed event positions. Unknown intervals remain unknown. Wyscout exact minutes are unavailable: no per-90 denominator is invented. Coordinate outliers are retained and reported, never clipped.\n\n"
    quality_text += "Missingness for every research column: `outputs/reports/missingness.csv`. Original labels, including unresolved broad roles: `POSITION_MAPPING.md`. Full machine-readable validation: `outputs/reports/data_quality.json`."
    quality_text += "\n\nThe separate [Week 6 quality report](../outputs/reports/week_06_quality.md) covers cleaned appearances, player-season aggregates and competition-season missingness after running the preprocessing stage."
    write_text(root / "docs/DATA_QUALITY_REPORT.md", quality_text)
    n_multi = int(history.is_multi_position_player.sum())
    manual = [s for s, v in statuses.items() if v.get("status") == "manual_access_required"]
    downloaded = [
        s
        for s in registry
        if any(e["source"] == s and e["output_datasets"] for e in store.entries.values())
    ]
    verification_path = root / "outputs/reports/verification.json"
    verification = read_json(verification_path) if verification_path.exists() else {}
    tests = verification.get("tests", {})
    test_answer = (
        ("YES. " + tests.get("output", "").splitlines()[-1])
        if tests.get("returncode") == 0
        else "Not yet verified; run python scripts/verify_project.py."
    )
    github = verification.get("github", {})
    github_answer = (
        "YES"
        if github.get("pushed")
        else "NO. " + github.get("reason", "Publication not performed.")
    )
    answers = [
        [1, "Successfully downloaded and processed", ", ".join(downloaded)],
        [2, "Manual access", ", ".join(manual) or "See source_status.json"],
        [3, "Primary matches", len(features[["source", "match_id"]].drop_duplicates())],
        [
            4,
            "Players with primary appearances",
            "; ".join(f"{s}: {v['players_with_appearances']}" for s, v in summary.items())
            + "; identities are NOT deduplicated across sources",
        ],
        [5, "Primary player-match observations", len(features)],
        [
            6,
            "Seasons / competitions",
            "; ".join(
                f"{s}: {', '.join(v['competitions'])}, {', '.join(v['season_ids_or_names'])}, {v['first_match']} to {v['last_match']}"
                for s, v in summary.items()
            ),
        ],
        [
            7,
            "Original labels",
            f"{len(mapping)} source/label pairs; all listed in docs/POSITION_MAPPING.md",
        ],
        [
            8,
            "All labels mapped?",
            "NO. Broad profile roles, Sweeper where encountered and absent labels remain UNKNOWN; see mapping.",
        ],
        [9, "UNKNOWN primary match labels", checks["unknown_player_match_positions"]],
        [
            10,
            "Players observed in multiple normalized positions",
            f"{n_multi}; includes short real intervals, not proof of adaptability",
        ],
        [
            11,
            "Primary research sources",
            ", ".join(sorted(features.source.unique()))
            + "; only eligible rows carry defensible initial outfield labels",
        ],
        [
            12,
            "Deliberately outside primary table",
            "Transfermarkt (validation), SkillCorner/PFF (tracking extension), Metrica (development sample), FIFA (ratings), market values (auxiliary), Last Row (educational accuracy limitations)",
        ],
        [
            13,
            "Synthetic/fabricated research rows?",
            "NO. Every normalized primary event ID verified against downloaded originals; raw hashes verified; fixtures isolated in tests.",
        ],
        [
            14,
            "Reproducible?",
            "YES for downloaded configuration with published endpoints/cached checksums; manual sources require lawful access; mutable Transfermarkt files require the same snapshot for byte-identical reproduction.",
        ],
        [
            15,
            "Automated tests",
            test_answer,
        ],
        [
            16,
            "Pushed to GitHub?",
            github_answer,
        ],
    ]
    week = "# Week 5: data workflow and exploratory preparation\n\nThis repository prepares observational evidence for later positional-compatibility modelling. No adaptability model has been trained.\n\n"
    week += "## Source investigations and access\n\n" + table(
        ["Source", "Status", "Role"],
        [
            [s, statuses.get(s, {}).get("status", "not_run"), v["research_usage"]]
            for s, v in registry.items()
        ],
    )
    week += "\n\n## Final verification\n\n" + table(["#", "Question", "Observed answer"], answers)
    week += "\n\n## Datasets produced\n\n" + table(
        ["Dataset", "Rows"], [[name, item["rows"]] for name, item in inventory.items()]
    )
    week += "\n\n## Methods and quality findings\n\nThree layers preserve untouched raw files, normalized provider tables and source-qualified research features. Position intervals survive match aggregation. Observed period endings determine StatsBomb playing time; shootouts are excluded from performance features. Wyscout event definitions remain distinct and its exact minutes and match roles remain missing. No cross-source player identities are accepted automatically. Feature allowlists separate labels and metadata from predictors.\n\n"
    week += f"Found {checks['upstream_backwards_lineup_intervals']} backwards upstream StatsBomb lineup intervals; reconstructed canonical intervals from event chronology and retained the originals for audit. UNKNOWN match labels: {checks['unknown_player_match_positions']}; unknown intervals by source: {checks['unknown_position_intervals']}. Missingness and coordinate diagnostics are in DATA_QUALITY_REPORT.md.\n\n"
    week += "## Decisions and next steps\n\nUse the complete configured World Cup event tournaments as the first reproducible sample, a selected Transfermarkt season for validation history, and one match per tracking provider. Increase competitions via configuration after inspecting source bias. Review source-specific feature semantics, persistent positional exposure thresholds and held-out-player validation before any model training. Obtain PFF/Kaggle access if useful; establish identity links with independently verified evidence.\n\n"
    week += "## Reproducibility\n\n```powershell\npython -m venv .venv\n.venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements-lock.txt\npython -m pip install -e . --no-deps\npython scripts/run_pipeline.py\npython scripts/verify_project.py\n```\n\nCached offline rerun: `python scripts/run_pipeline.py --offline`. Exact scope: `config/pipeline.yaml`. Machine-readable source status, checksums, configuration and package versions accompany the reports."
    attribution = "\n\nData source: **StatsBomb** (and Wyscout for the indicated comparison tables).\n\n![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)"
    write_text(root / "outputs/reports/week5_summary.md", week + attribution)
    write_text(root / "docs/DATA_QUALITY_REPORT.md", quality_text + attribution)
    return checks


def data_dictionary(store, frame, availability):
    identifiers = {
        "source",
        "competition_id",
        "competition",
        "season_id",
        "season",
        "match_id",
        "match_date",
        "team_id",
        "team",
        "opponent",
        "player_id",
        "player_name",
    }
    labels = {
        "normalized_position",
        "source_position",
        "position_group",
        "position_basis",
        "dominant_position_share",
        "positions_observed",
        "observed_match_positions",
        "eligible_for_model",
    }
    metrics = set(COUNTS + CONTINUOUS) | {f"{c}_per90" for c in COUNTS + ["xg", "carry_distance"]}
    groups = {"IDENTIFIERS": [], "LABELS": [], "PERFORMANCE_FEATURES": [], "AUXILIARY_METADATA": []}
    for column in frame:
        group = (
            "IDENTIFIERS"
            if column in identifiers
            else "LABELS"
            if column in labels
            else "PERFORMANCE_FEATURES"
            if column in metrics
            else "AUXILIARY_METADATA"
        )
        groups[group].append(column)
    write_json(store.root / "config/feature_groups.json", groups)
    text = "# Data dictionary\n\nAll IDs are source-local strings. Never join on player ID alone. Dates are source match dates. Missing values are null, never imputed. Features are source-dependent measurements, not automatically comparable across providers.\n\n"
    text += "## Research schemas\n\n`player_match_features`: one source/player/match; dominant observed position and its duration share are label metadata. `player_match_positions`: individual observed intervals (StatsBomb) or unobserved profile roles (Wyscout). `player_match_position_features`: event features assigned to their actual chronological position intervals. `player_position_profiles`: one source/player/position using those intervals; totals, per-90 totals and explicitly named means of match-position summaries. `player_position_history`: observed positions, matches and minutes by position, dates, primary position (greatest minutes; ties UNKNOWN). `player_identity_map`: namespaced IDs; candidate matches remain unresolved.\n\n"
    text += "## Feature definitions\n\n"
    text += "All count features count provider-coded events, not inferred actions. Per-90 is count / observed minutes × 90; unavailable/nonpositive denominators yield null. Shootouts (period 5) are excluded. Passes include provider passes; Wyscout adds explicitly recorded free-kick passes, corners, goal kicks and throw-ins. Completed passes use StatsBomb absence of pass outcome or Wyscout accurate/inaccurate tags. Completion percentage is 100 × completions / attempts, undefined with zero attempts.\n\n"
    text += "Forward/backward/lateral passes have normalized longitudinal displacement >1, <-1, or between -1 and 1. Long passes have normalized Euclidean length ≥30. Average pass length and carry distance use normalized coordinate units, **not metres**. Coordinate-derived pass counts become null if any pass lacks a valid start/end coordinate. Means use available valid coordinates and retain denominator diagnostics. Final-third entry crosses x=66.667 from below. Penalty-area entry uses the operational normalized rectangle x≥83, 21≤y≤79, from outside; these are zone proxies, not exact pitch dimensions. No progressive pass/carry metric is implemented yet.\n\n"
    text += "Crosses use StatsBomb cross flag / Wyscout cross subtype. Key passes use StatsBomb shot_assist / Wyscout tag 302. StatsBomb carries and dribbles are explicit events; Wyscout take-on tags 503/504 define its dribble measure. Success uses Complete (StatsBomb) or Won (Wyscout). Shots include Wyscout free-kick shots and penalties. Shots on target: StatsBomb Goal/Saved/Saved to Post; Wyscout goal or goal-mouth location tags 1201–1209. Own goals are excluded from player shot-goal counts. xG is only actual StatsBomb shot xG; unsupported Wyscout xG is null.\n\n"
    text += "StatsBomb tackles/defensive_duels count Duel/Tackle; its aerial_duels currently counts aerial-lost duels (provider-specific, not all aerial contests). Wyscout tackles use sliding-tackle tag 1601, interceptions use tag 1401, defensive_duels use Ground defending duel and aerial_duels use Air duel. Other StatsBomb defensive metrics use their named event types. Wyscout pressures, blocks, ball recoveries and carries are unsupported/null. Events in zones count recorded located events, **not unique touches**. Spatial moments use all valid located player events, population standard deviation (ddof=0), and available valid pass coordinates.\n\n"
    text += "Profile count totals propagate missing component counts; per-90 uses total counts / total minutes (never averages match per-90s). Continuous `_match_mean` fields are unweighted means of available match-position summaries, not pooled event means/medians. Short appearances remain in every canonical table. Initial eligibility requires ≥30 minutes, ≥80% in a dominant known match position and an outfield role. Thresholds are configurable. Multiple observed roles are not evidence of successful adaptability.\n\n"
    text += "## Explicit column groups\n\nOnly the PERFORMANCE_FEATURES allowlist may later be considered as predictors. `started`, minutes, identifiers, provenance and all labels remain outside that list. FIFA ratings and market value are never included. Machine-readable groups: `config/feature_groups.json`.\n\n"
    text += table(
        ["Column", "Type", "Group"],
        [
            [c, str(frame[c].dtype), next(g for g, cols in groups.items() if c in cols)]
            for c in frame
        ],
    )
    text += "\n\n## Features supported by source\n\n" + table(
        ["Feature"] + list(availability),
        [
            [f] + ["supported" if values[f] else "unavailable" for values in availability.values()]
            for f in COUNTS + CONTINUOUS
        ],
    )
    text += "\n\n`source_file` and `source_record_id` are JSON arrays for aggregated rows; individual normalized rows use scalar strings. Arrays are lineage sets, not parallel positional lists. `ingestion_timestamp` is the latest contributing local retrieval time. `transformation_version` identifies this implementation. Raw payloads preserve provider representation; detailed native schemas and row counts are in `outputs/reports/dataset_inventory.json`."
    text += "\n\nNew cleaned match and player-season outputs, assist annotations, coverage fields and separate transfer-tier placeholders are documented in the [Week 6 data dictionary](week_06_data_dictionary.md)."
    write_text(store.root / "docs/DATA_DICTIONARY.md", text)
