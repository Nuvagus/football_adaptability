"""Measured Week 6 inventory, missingness, feature dictionary and quality reports."""

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from positional_adaptability.core import sha256, write_json
from positional_adaptability.processing.preprocessing import TOTALS
from positional_adaptability.reporting import table, write_text


def audit_inventory(store):
    """Inspect every upstream Parquet schema and count actual nulls before cleaning."""
    inventory, missingness = {}, []
    with duckdb.connect() as connection:
        for path in sorted((store.root / "data/processed").rglob("*.parquet")):
            if path.name.startswith(
                (
                    "events_player_",
                    "transfermarkt_player_",
                    "events_quarantined_",
                    "transfermarkt_quarantined_",
                )
            ):
                continue
            name = path.relative_to(store.root).as_posix()
            parquet = pq.ParquetFile(path)
            columns = parquet.schema_arrow.names
            expressions = [
                f'count(*) - count("{c.replace(chr(34), chr(34) * 2)}")' for c in columns
            ]
            counts = connection.execute(
                "SELECT " + ",".join(expressions) + " FROM read_parquet(?)", [str(path)]
            ).fetchone()
            rows = parquet.metadata.num_rows
            inventory[name] = {
                "rows": rows,
                "columns": {field.name: str(field.type) for field in parquet.schema_arrow},
                "sha256": sha256(path),
            }
            for column, count in zip(columns, counts):
                missingness.append(
                    {
                        "dataset": name,
                        "feature": column,
                        "rows": rows,
                        "missing_count": count,
                        "missing_pct": 100 * count / rows if rows else None,
                    }
                )
    report = store.root / "outputs/reports"
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "week_06_input_inventory.json", inventory)
    pd.DataFrame(missingness).to_csv(report / "week_06_input_missingness.csv", index=False)


def grouped_missingness(outputs):
    rows = []
    for dataset, frame in outputs.items():
        for key, group in frame.groupby(
            ["source", "competition_key", "competition", "season_id", "season"],
            dropna=False,
            sort=True,
        ):
            for feature in frame:
                count = int(group[feature].isna().sum())
                rows.append(
                    {
                        "dataset": dataset,
                        **dict(
                            zip(
                                [
                                    "source",
                                    "competition_key",
                                    "competition",
                                    "source_season_id",
                                    "season",
                                ],
                                key,
                            )
                        ),
                        "feature": feature,
                        "rows": len(group),
                        "missing_count": count,
                        "missing_pct": round(100 * count / len(group), 6),
                    }
                )
    return pd.DataFrame(rows)


def feature_dictionary(outputs):
    definitions = {
        "appearances": "Count of retained real appearances in this source/competition/season; not scheduled fixtures.",
        "minutes_played": "Source appearance minutes; season total is null if any contributing appearance is missing.",
        "assists": "StatsBomb pass.goal_assist; Wyscout explicit tag 301; Transfermarkt reported appearance assists. Shootouts excluded for event sources.",
        "canonical_player_id": "Source-qualified player ID; does not merge people across providers.",
        "competition_key": "Source + ':' + native competition ID; includes cups/tournaments, not only leagues.",
        "season_key": "Source-qualified competition + ':' + native season ID.",
        "season": "Explicit mapped tournament year or unchanged Transfermarkt provider season code.",
        "source_season": "Original source season label before normalization.",
        "season_definition": "States whether season is an explicit tournament year or provider code.",
        "season_date_outlier": "Date outside expected season-year window; domestic provider exceptions retained for review.",
        "season_date_outlier_matches": "Number of retained flagged dates within this provider season.",
        "team_ids": "Sorted JSON list of clubs/national teams actually observed within this player-season.",
        "multiple_teams_observed": "Multiple teams in the observed data; does not assert a transfer or destination tier.",
        "player_name_variants": "Count of distinct display names within this player-season; never a merge key.",
        "normalized_position": "Existing eight-class taxonomy or UNKNOWN; season label uses observed interval minutes, ties UNKNOWN.",
        "observed_positions": "Known roles with positive observed interval minutes in this season.",
        "has_multiple_observed_positions": "Descriptive exposure flag; not a validated positional adaptability target.",
        "reported_position_labels": "Normalized match/starting labels, including UNKNOWN; not interval exposure.",
        "eligible_for_model": "Existing match-level 30-minute / 80%-dominant-position outfield rule plus registry identity integrity.",
        "eligible_position_model_matches": "Count of this season's matches passing the position-label rule; not a season target.",
        "position_model_exclusion_reasons": "Semicolon-separated, nonexclusive reasons; appearance is retained in the cleaned table.",
        "transfer_destination_tier": "Nullable integer, currently all null: no configured tiers or dated transfers exist.",
        "transfer_tier_status": "Why the separate transfer destination label is unavailable.",
        "identity_in_registry": "Exact source/player pair found in existing identity map; no name-based linking.",
        "pass_completion_pct": "100 * completed_passes / passes; null for missing components or zero attempts.",
        "first_match_date": "Earliest contributing match date; season aggregates are usable only after last_match_date.",
        "last_match_date": "Latest contributing match date; do not use full-season features before this date.",
        "input_row": "Zero-based row number in the prepared upstream input, for tracing cleaning decisions.",
    }
    records = []
    for dataset, frame in outputs.items():
        for column in frame:
            group = "metadata_or_label"
            description = definitions.get(
                column,
                "Preserved source/context field; see docs/DATA_DICTIONARY.md and the upstream schema inventory.",
            )
            if column in TOTALS:
                group = "observed_measurement"
                description = definitions.get(
                    column,
                    "Provider-defined observed metric; season totals require all contributing matches. Definitions and units: docs/DATA_DICTIONARY.md.",
                )
            elif column.endswith("_per90"):
                group = "derived_performance"
                description = f"90 * {column.removesuffix('_per90')} / minutes_played; null without a positive measured denominator or numerator."
            elif column.endswith("_observed_matches"):
                group = "coverage"
                description = "Number of contributing appearances with this metric measured; compare with appearances."
            elif column == "pass_completion_pct":
                group = "derived_performance"
            records.append(
                {
                    "dataset": dataset,
                    "feature": column,
                    "dtype": str(frame[column].dtype),
                    "group": group,
                    "description": description,
                }
            )
    return pd.DataFrame(records)


def write_reports(store, outputs, summary):
    report = store.root / "outputs/reports"
    missingness = grouped_missingness(outputs)
    missingness.to_csv(report / "week_06_missingness_by_competition_season.csv", index=False)
    feature_dictionary(outputs).to_csv(report / "week_06_data_dictionary.csv", index=False)
    metrics = TOTALS + [c + "_per90" for c in TOTALS] + ["pass_completion_pct"]
    availability = missingness[missingness.feature.isin(metrics)].copy()
    availability["recommendation"] = availability.missing_pct.map(
        lambda value: (
            "unavailable_in_this_group"
            if value == 100
            else "partial_measurement_keep_null_and_review"
            if value > 0
            else "complete_review_provider_semantics_before_pooling"
        )
    )
    availability.to_csv(report / "week_06_feature_availability.csv", index=False)
    # Explicit allowlists exclude identifiers, transfer outcomes and positional labels.
    write_json(
        report / "week_06_feature_groups.json",
        {
            "observed_performance": TOTALS,
            "derived_performance": [c + "_per90" for c in TOTALS] + ["pass_completion_pct"],
            "warning": "Candidate measurements only, not a fitted universal model matrix. Consult availability by source/competition/season; fit any imputer on training folds only.",
            "excluded_predictors": [
                "transfer_destination_tier",
                "normalized_position",
                "has_multiple_observed_positions",
                "canonical_player_id",
                "eligible_for_model",
                "eligible_position_model_matches",
                "team_ids",
            ],
        },
    )
    dataset_rows = []
    for name, frame in outputs.items():
        dataset_rows.append(
            [
                name,
                len(frame),
                len(frame.columns),
                frame.canonical_player_id.nunique(),
                frame.competition_key.nunique(),
            ]
        )
    summary["output_datasets"] = {
        name: {"rows": len(df), "columns": len(df.columns)} for name, df in outputs.items()
    }
    coverage = []
    for name, frame in outputs.items():
        if not name.endswith("_clean"):
            continue
        for source, group in frame.groupby("source"):
            coverage.append(
                [
                    source,
                    len(group),
                    group.player_id.nunique(),
                    int(group.minutes_played.isna().sum()),
                    f"{100 * group.minutes_played.isna().mean():.4f}%",
                    int(group.normalized_position.eq("UNKNOWN").sum()),
                    int(group.eligible_for_model.sum()),
                    int((~group.identity_in_registry).sum()),
                ]
            )
    text = "# Week 6 data quality report\n\nGenerated from the local snapshot by `python scripts/preprocess_data.py`. Counts refer to real observations; source-qualified players are not deduplicated people across providers.\n\n"
    text += table(
        [
            "Dataset (Parquet under data/processed/research)",
            "Rows",
            "Columns",
            "Source-qualified players",
            "Competitions",
        ],
        dataset_rows,
    )
    text += "\n\n" + table(
        [
            "Source",
            "Clean appearances",
            "Players",
            "Missing minutes",
            "Missing minutes %",
            "UNKNOWN match label",
            "Eligible position matches",
            "Unregistered identities",
        ],
        coverage,
    )
    text += "\n\n## Cleaning and exclusion counts\n\n"
    for name in ["events", "transfermarkt"]:
        counts = summary[name]
        text += f"**{name}:** {counts['input_rows']:,} input rows; {counts['exact_duplicate_rows_removed']:,} exact copies removed; {counts['quarantined_rows']:,} rows quarantined; {counts['invalid_cell_actions']:,} invalid cell actions; {counts['clean_rows']:,} retained.\n\n"
        text += "Position-model exclusion counts overlap; they do not remove rows from the general cleaned data:\n\n"
        text += (
            table(["Reason", "Matches"], sorted(counts["model_exclusions_nonexclusive"].items()))
            + "\n\n"
        )
    text += f"All {summary['raw_files_sha256_verified']} registered raw file hashes were verified before processing. Upstream Parquet hashes and schemas are recorded in `week_06_input_inventory.json`. Identity registry: {summary['identity_registry_rows']:,} source-qualified IDs; zero cross-source links used.\n\n"
    text += "## Missingness and usable features\n\n"
    text += "`week_06_missingness_by_competition_season.csv` gives missing counts and percentages for every processed column, grouped by source, competition and season. `week_06_input_missingness.csv` covers every upstream Parquet column. `week_06_feature_availability.csv` distinguishes unavailable, partially measured and complete metrics. No league is removed for feature coverage. Structural missingness requires a source-specific feature choice; complete measurement alone does not establish equivalent provider semantics.\n\n"
    text += "Wyscout's exact minutes, per-90 rates, carries, carry distance, xG, pressures, blocks and ball recoveries remain unavailable. Transfermarkt supports goals, assists and reported minutes; event-only statistics stay null. Undefined ratios and invalid statistics stay null. Season totals require all component appearances to be observed; each total has an observed-match count. Null totals do not erase the real match-level measurements.\n\n"
    text += "## Integrity and limitations\n\n"
    text += "Executed output checks verify unique keys, essential IDs, identity namespaces, position mappings, nonnegative finite statistics, minute bounds, season aggregation, per-90 arithmetic, completion percentages and unassigned transfer tiers. Record-level issue CSV and quarantine Parquet files preserve exclusion reasons; originals remain unchanged.\n\n"
    text += f"Transfermarkt has {summary['transfermarkt']['season_date_outlier_matches']} appearance dates outside the ordinary provider-season year window. These are retained and flagged because the source itself assigns those games to season 2022. Multiple teams within a season are recorded, not interpreted as a transfer. Generic profile and starting-position labels are not interval position evidence.\n\n"
    text += f"Competition names are unavailable for {summary['transfermarkt']['missing_competition_name_matches']:,} Transfermarkt appearances (native IDs: {', '.join(summary['transfermarkt']['unresolved_competition_ids'])}); their IDs and statistics remain usable. Name variants occur in {summary['events']['player_seasons_with_name_variants']} event player-season(s), and {summary['transfermarkt']['player_seasons_with_multiple_teams']} Transfermarkt player-seasons contain more than one team. These diagnostics do not trigger name-based merges or automatic exclusions.\n\n"
    text += "No Sofascore panel, 12-league selection, UEFA ranking configuration, tier boundaries or dated transfers are present. Transfer destination tiers remain null, separate from descriptive positional exposure. This dataset supports later experiment design; it does not establish a positional adaptability target or a universally complete model matrix. Full-season summaries must not predict earlier matches in that season; use chronological splits and train-only fitted transformations. No current-club or current market-value profile is joined to historical features.\n\n"
    text += "**Attribution:** StatsBomb and Wyscout event data; Transfermarkt data distributed by dcaribou. Existing source definitions, licences and provider limitations remain in docs/DATA_SOURCES.md and docs/DATA_DICTIONARY.md.\n"
    text += "\n![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)\n"
    write_text(report / "week_06_quality.md", text)
    # A compact aggregate CSV is convenient for exploratory analysis; Parquet is canonical.
    for name, frame in outputs.items():
        if name.endswith("_season"):
            frame.drop(columns=["source_record_id", "source_file"]).to_csv(
                store.root / f"data/processed/research/{name}.csv", index=False
            )
