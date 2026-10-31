# Week 6 data dictionary

Canonical outputs are Parquet files under `data/processed/research/`. Missing
values mean unavailable or undefined, never an assumed zero. The generated
`outputs/reports/week_06_data_dictionary.csv` lists every output column and dtype.

| Fields | Meaning |
| --- | --- |
| `source`, `player_id`, `match_id`, `team_id`, `competition_id`, `season_id` | Original provider identifiers as strings. Match keys are source/match/player. |
| `canonical_player_id`, `competition_key`, `season_key` | Source-qualified identifiers; no cross-source player or competition merge. |
| `season`, `source_season`, `season_definition` | Explicit tournament year or unchanged provider season code; original label preserved at match level. |
| `player_name`, `normalized_player_name` | Original display name plus whitespace/Unicode/case-normalized audit name; neither is a join key. |
| `goals`, `assists`, `passes`, `completed_passes`, other event counts | Observed provider measurements. Season totals require every component to be known. Existing event definitions: [DATA_DICTIONARY.md](DATA_DICTIONARY.md). |
| `xg`, `carry_distance` | Actual source measurements where supported; carry distance uses normalized pitch units, not metres. |
| `minutes_played`, `minutes_basis` | Observed or provider-reported minutes; methods differ by source. No Wyscout denominator is invented. |
| `*_per90` | Derived measurement × 90 / minutes; missing without positive minutes or a measured numerator. |
| `pass_completion_pct` | Derived completed passes / passes × 100; missing for zero attempts. |
| `appearances`, `starts` | Number of retained appearances and recorded starts within a player/competition/season. Starts remain null if any contributing starting status is unknown. |
| `*_observed_matches` | Number of appearance rows with the named measurement known, including measured zeroes. |
| `team_ids`, `team_count`, `multiple_teams_observed` | Observed team membership within the aggregate; multiple teams do not establish a transfer. |
| `first_match_date`, `last_match_date` | Dates bounding the contributing observations. Aggregates must not predict observations before their last date. |
| `normalized_position`, `position_group`, `source_position`, `position_basis` | Existing position mapping and evidence basis. UNKNOWN survives; a starting label is not interval exposure. |
| `observed_positions`, `has_multiple_observed_positions` | Positions with positive observed interval minutes in this season; not a positional adaptability target. |
| `reported_position_labels` | Distinct normalized match labels retained separately from observed interval exposure. |
| `eligible_for_model`, `position_model_exclusion_reasons` | Match-level eligibility under the existing 30-minute/80%-dominance outfield rule, primary-source and registry checks. Ineligible rows remain in cleaned data. |
| `eligible_position_model_matches` | Number of eligible matches contributing to a season; no season-level outcome is inferred. |
| `identity_in_registry` | Exact source/player membership in the identity registry. |
| `season_date_outlier`, `season_date_outlier_matches` | Provider-season date anomalies retained for review. |
| `transfer_destination_tier`, `transfer_tier_status` | Separate transfer outcome placeholder; null because rules and dated transfer observations are absent. |
| `source_file`, `source_record_id`, timestamps/version fields | Retained lineage. Aggregates hold JSON sets, not parallel arrays. `preprocessing_version` identifies Week 6 rules. |

Raw measurements and derived rates have separate names and feature groups in
`outputs/reports/week_06_feature_groups.json`. The historical input tables remain
unchanged. The season CSV convenience exports omit `source_file` and
`source_record_id`; use Parquet for full lineage. Transfermarkt's match-specific
`appearance_id` and `game_lineups_id` survive in its cleaned match table; season
lineage retains appearance IDs through `source_record_id`.
