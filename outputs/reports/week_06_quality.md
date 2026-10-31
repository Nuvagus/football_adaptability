# Week 6 data quality report

Generated from the local snapshot by `python scripts/preprocess_data.py`. Counts refer to real observations; source-qualified players are not deduplicated people across providers.

| Dataset (Parquet under data/processed/research) | Rows | Columns | Source-qualified players | Competitions |
| --- | --- | --- | --- | --- |
| events_player_match_clean | 3785 | 117 | 1284 | 2 |
| events_player_season | 1284 | 127 | 1284 | 2 |
| transfermarkt_player_match_clean | 143562 | 122 | 7222 | 41 |
| transfermarkt_player_season | 13956 | 127 | 7222 | 41 |

| Source | Clean appearances | Players | Missing minutes | Missing minutes % | UNKNOWN match label | Eligible position matches | Unregistered identities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| statsbomb | 1995 | 680 | 0 | 0.0000% | 0 | 1359 | 0 |
| wyscout | 1790 | 604 | 1790 | 100.0000% | 1790 | 0 | 0 |
| transfermarkt | 143562 | 7222 | 0 | 0.0000% | 799 | 0 | 0 |

## Cleaning and exclusion counts

**events:** 3,785 input rows; 0 exact copies removed; 0 rows quarantined; 0 invalid cell actions; 3,785 retained.

Position-model exclusion counts overlap; they do not remove rows from the general cleaned data:

| Reason | Matches |
| --- | --- |
| below_minimum_minutes | 348 |
| dominant_position_share_unavailable_or_low | 1975 |
| goalkeeper | 131 |
| identity_not_in_registry | 0 |
| minutes_unavailable | 1790 |
| position_not_observed_interval | 1790 |
| source_outside_primary_research | 0 |
| unknown_position | 1790 |

**transfermarkt:** 143,562 input rows; 0 exact copies removed; 0 rows quarantined; 0 invalid cell actions; 143,562 retained.

Position-model exclusion counts overlap; they do not remove rows from the general cleaned data:

| Reason | Matches |
| --- | --- |
| below_minimum_minutes | 32411 |
| dominant_position_share_unavailable_or_low | 143562 |
| goalkeeper | 9428 |
| identity_not_in_registry | 0 |
| minutes_unavailable | 0 |
| position_not_observed_interval | 143562 |
| source_outside_primary_research | 143562 |
| unknown_position | 799 |

All 170 registered raw file hashes were verified before processing. Upstream Parquet hashes and schemas are recorded in `week_06_input_inventory.json`. Identity registry: 54,581 source-qualified IDs; zero cross-source links used.

## Missingness and usable features

`week_06_missingness_by_competition_season.csv` gives missing counts and percentages for every processed column, grouped by source, competition and season. `week_06_input_missingness.csv` covers every upstream Parquet column. `week_06_feature_availability.csv` distinguishes unavailable, partially measured and complete metrics. No league is removed for feature coverage. Structural missingness requires a source-specific feature choice; complete measurement alone does not establish equivalent provider semantics.

Wyscout's exact minutes, per-90 rates, carries, carry distance, xG, pressures, blocks and ball recoveries remain unavailable. Transfermarkt supports goals, assists and reported minutes; event-only statistics stay null. Undefined ratios and invalid statistics stay null. Season totals require all component appearances to be observed; each total has an observed-match count. Null totals do not erase the real match-level measurements.

## Integrity and limitations

Executed output checks verify unique keys, essential IDs, identity namespaces, position mappings, nonnegative finite statistics, minute bounds, season aggregation, per-90 arithmetic, completion percentages and unassigned transfer tiers. Record-level issue CSV and quarantine Parquet files preserve exclusion reasons; originals remain unchanged.

Transfermarkt has 123 appearance dates outside the ordinary provider-season year window. These are retained and flagged because the source itself assigns those games to season 2022. Multiple teams within a season are recorded, not interpreted as a transfer. Generic profile and starting-position labels are not interval position evidence.

Competition names are unavailable for 2,101 Transfermarkt appearances (native IDs: CGB, KLUB, POCP); their IDs and statistics remain usable. Name variants occur in 1 event player-season(s), and 288 Transfermarkt player-seasons contain more than one team. These diagnostics do not trigger name-based merges or automatic exclusions.

No Sofascore panel, 12-league selection, UEFA ranking configuration, tier boundaries or dated transfers are present. Transfer destination tiers remain null, separate from descriptive positional exposure. This dataset supports later experiment design; it does not establish a positional adaptability target or a universally complete model matrix. Full-season summaries must not predict earlier matches in that season; use chronological splits and train-only fitted transformations. No current-club or current market-value profile is joined to historical features.

**Attribution:** StatsBomb and Wyscout event data; Transfermarkt data distributed by dcaribou. Existing source definitions, licences and provider limitations remain in docs/DATA_SOURCES.md and docs/DATA_DICTIONARY.md.

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

