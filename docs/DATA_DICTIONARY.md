# Data dictionary

All IDs are source-local strings. Never join on player ID alone. Dates are source match dates. Missing values are null, never imputed. Features are source-dependent measurements, not automatically comparable across providers.

## Research schemas

`player_match_features`: one source/player/match; dominant observed position and its duration share are label metadata. `player_match_positions`: individual observed intervals (StatsBomb) or unobserved profile roles (Wyscout). `player_match_position_features`: event features assigned to their actual chronological position intervals. `player_position_profiles`: one source/player/position using those intervals; totals, per-90 totals and explicitly named means of match-position summaries. `player_position_history`: observed positions, matches and minutes by position, dates, primary position (greatest minutes; ties UNKNOWN). `player_identity_map`: namespaced IDs; candidate matches remain unresolved.

## Feature definitions

All count features count provider-coded events, not inferred actions. Per-90 is count / observed minutes × 90; unavailable/nonpositive denominators yield null. Shootouts (period 5) are excluded. Passes include provider passes; Wyscout adds explicitly recorded free-kick passes, corners, goal kicks and throw-ins. Completed passes use StatsBomb absence of pass outcome or Wyscout accurate/inaccurate tags. Completion percentage is 100 × completions / attempts, undefined with zero attempts.

Forward/backward/lateral passes have normalized longitudinal displacement >1, <-1, or between -1 and 1. Long passes have normalized Euclidean length ≥30. Average pass length and carry distance use normalized coordinate units, **not metres**. Coordinate-derived pass counts become null if any pass lacks a valid start/end coordinate. Means use available valid coordinates and retain denominator diagnostics. Final-third entry crosses x=66.667 from below. Penalty-area entry uses the operational normalized rectangle x≥83, 21≤y≤79, from outside; these are zone proxies, not exact pitch dimensions. No progressive pass/carry metric is implemented yet.

Crosses use StatsBomb cross flag / Wyscout cross subtype. Key passes use StatsBomb shot_assist / Wyscout tag 302. StatsBomb carries and dribbles are explicit events; Wyscout take-on tags 503/504 define its dribble measure. Success uses Complete (StatsBomb) or Won (Wyscout). Shots include Wyscout free-kick shots and penalties. Shots on target: StatsBomb Goal/Saved/Saved to Post; Wyscout goal or goal-mouth location tags 1201–1209. Own goals are excluded from player shot-goal counts. xG is only actual StatsBomb shot xG; unsupported Wyscout xG is null.

StatsBomb tackles/defensive_duels count Duel/Tackle; its aerial_duels currently counts aerial-lost duels (provider-specific, not all aerial contests). Wyscout tackles use sliding-tackle tag 1601, interceptions use tag 1401, defensive_duels use Ground defending duel and aerial_duels use Air duel. Other StatsBomb defensive metrics use their named event types. Wyscout pressures, blocks, ball recoveries and carries are unsupported/null. Events in zones count recorded located events, **not unique touches**. Spatial moments use all valid located player events, population standard deviation (ddof=0), and available valid pass coordinates.

Profile count totals propagate missing component counts; per-90 uses total counts / total minutes (never averages match per-90s). Continuous `_match_mean` fields are unweighted means of available match-position summaries, not pooled event means/medians. Short appearances remain in every canonical table. Initial eligibility requires ≥30 minutes, ≥80% in a dominant known match position and an outfield role. Thresholds are configurable. Multiple observed roles are not evidence of successful adaptability.

## Explicit column groups

Only the PERFORMANCE_FEATURES allowlist may later be considered as predictors. `started`, minutes, identifiers, provenance and all labels remain outside that list. FIFA ratings and market value are never included. Machine-readable groups: `config/feature_groups.json`.

| Column | Type | Group |
| --- | --- | --- |
| source | object | IDENTIFIERS |
| match_id | object | IDENTIFIERS |
| player_id | object | IDENTIFIERS |
| competition_id | object | IDENTIFIERS |
| competition | object | IDENTIFIERS |
| season_id | object | IDENTIFIERS |
| season | object | IDENTIFIERS |
| match_date | object | IDENTIFIERS |
| team_id | object | IDENTIFIERS |
| team | object | IDENTIFIERS |
| opponent | object | IDENTIFIERS |
| player_name | object | IDENTIFIERS |
| position_basis | object | LABELS |
| minutes_basis | object | AUXILIARY_METADATA |
| match_duration_minutes | float64 | AUXILIARY_METADATA |
| source_file | object | AUXILIARY_METADATA |
| source_record_id | object | AUXILIARY_METADATA |
| ingestion_timestamp | object | AUXILIARY_METADATA |
| transformation_version | object | AUXILIARY_METADATA |
| normalized_position | object | LABELS |
| position_group | object | LABELS |
| source_position | object | LABELS |
| minutes_played | float64 | AUXILIARY_METADATA |
| started | bool | AUXILIARY_METADATA |
| dominant_position_share | float64 | LABELS |
| positions_observed | object | LABELS |
| observed_match_positions | int64 | LABELS |
| is_generated | bool | AUXILIARY_METADATA |
| passes | int64 | PERFORMANCE_FEATURES |
| completed_passes | float64 | PERFORMANCE_FEATURES |
| forward_passes | float64 | PERFORMANCE_FEATURES |
| backward_passes | float64 | PERFORMANCE_FEATURES |
| lateral_passes | float64 | PERFORMANCE_FEATURES |
| long_passes | float64 | PERFORMANCE_FEATURES |
| crosses | int64 | PERFORMANCE_FEATURES |
| key_passes | int64 | PERFORMANCE_FEATURES |
| passes_into_final_third | float64 | PERFORMANCE_FEATURES |
| passes_into_penalty_area | float64 | PERFORMANCE_FEATURES |
| carries | float64 | PERFORMANCE_FEATURES |
| dribbles | int64 | PERFORMANCE_FEATURES |
| successful_dribbles | int64 | PERFORMANCE_FEATURES |
| shots | int64 | PERFORMANCE_FEATURES |
| shots_on_target | int64 | PERFORMANCE_FEATURES |
| goals | int64 | PERFORMANCE_FEATURES |
| events_in_final_third | int64 | PERFORMANCE_FEATURES |
| events_in_penalty_area | int64 | PERFORMANCE_FEATURES |
| tackles | int64 | PERFORMANCE_FEATURES |
| interceptions | int64 | PERFORMANCE_FEATURES |
| pressures | float64 | PERFORMANCE_FEATURES |
| blocks | float64 | PERFORMANCE_FEATURES |
| clearances | int64 | PERFORMANCE_FEATURES |
| defensive_duels | int64 | PERFORMANCE_FEATURES |
| aerial_duels | int64 | PERFORMANCE_FEATURES |
| ball_recoveries | float64 | PERFORMANCE_FEATURES |
| carry_distance | float64 | PERFORMANCE_FEATURES |
| xg | float64 | PERFORMANCE_FEATURES |
| average_pass_length | float64 | PERFORMANCE_FEATURES |
| average_x | float64 | PERFORMANCE_FEATURES |
| average_y | float64 | PERFORMANCE_FEATURES |
| median_x | float64 | PERFORMANCE_FEATURES |
| median_y | float64 | PERFORMANCE_FEATURES |
| x_std | float64 | PERFORMANCE_FEATURES |
| y_std | float64 | PERFORMANCE_FEATURES |
| average_pass_origin_x | float64 | PERFORMANCE_FEATURES |
| average_pass_origin_y | float64 | PERFORMANCE_FEATURES |
| average_pass_destination_x | float64 | PERFORMANCE_FEATURES |
| average_pass_destination_y | float64 | PERFORMANCE_FEATURES |
| pass_completion_pct | float64 | PERFORMANCE_FEATURES |
| located_events | int64 | AUXILIARY_METADATA |
| coordinate_complete_passes | int64 | AUXILIARY_METADATA |
| eligible_for_model | bool | LABELS |
| passes_per90 | float64 | PERFORMANCE_FEATURES |
| completed_passes_per90 | float64 | PERFORMANCE_FEATURES |
| forward_passes_per90 | float64 | PERFORMANCE_FEATURES |
| backward_passes_per90 | float64 | PERFORMANCE_FEATURES |
| lateral_passes_per90 | float64 | PERFORMANCE_FEATURES |
| long_passes_per90 | float64 | PERFORMANCE_FEATURES |
| crosses_per90 | float64 | PERFORMANCE_FEATURES |
| key_passes_per90 | float64 | PERFORMANCE_FEATURES |
| passes_into_final_third_per90 | float64 | PERFORMANCE_FEATURES |
| passes_into_penalty_area_per90 | float64 | PERFORMANCE_FEATURES |
| carries_per90 | float64 | PERFORMANCE_FEATURES |
| dribbles_per90 | float64 | PERFORMANCE_FEATURES |
| successful_dribbles_per90 | float64 | PERFORMANCE_FEATURES |
| shots_per90 | float64 | PERFORMANCE_FEATURES |
| shots_on_target_per90 | float64 | PERFORMANCE_FEATURES |
| goals_per90 | float64 | PERFORMANCE_FEATURES |
| events_in_final_third_per90 | float64 | PERFORMANCE_FEATURES |
| events_in_penalty_area_per90 | float64 | PERFORMANCE_FEATURES |
| tackles_per90 | float64 | PERFORMANCE_FEATURES |
| interceptions_per90 | float64 | PERFORMANCE_FEATURES |
| pressures_per90 | float64 | PERFORMANCE_FEATURES |
| blocks_per90 | float64 | PERFORMANCE_FEATURES |
| clearances_per90 | float64 | PERFORMANCE_FEATURES |
| defensive_duels_per90 | float64 | PERFORMANCE_FEATURES |
| aerial_duels_per90 | float64 | PERFORMANCE_FEATURES |
| ball_recoveries_per90 | float64 | PERFORMANCE_FEATURES |
| carry_distance_per90 | float64 | PERFORMANCE_FEATURES |
| xg_per90 | float64 | PERFORMANCE_FEATURES |

## Features supported by source

| Feature | statsbomb | wyscout |
| --- | --- | --- |
| passes | supported | supported |
| completed_passes | supported | supported |
| forward_passes | supported | supported |
| backward_passes | supported | supported |
| lateral_passes | supported | supported |
| long_passes | supported | supported |
| crosses | supported | supported |
| key_passes | supported | supported |
| passes_into_final_third | supported | supported |
| passes_into_penalty_area | supported | supported |
| carries | supported | unavailable |
| dribbles | supported | supported |
| successful_dribbles | supported | supported |
| shots | supported | supported |
| shots_on_target | supported | supported |
| goals | supported | supported |
| events_in_final_third | supported | supported |
| events_in_penalty_area | supported | supported |
| tackles | supported | supported |
| interceptions | supported | supported |
| pressures | supported | unavailable |
| blocks | supported | unavailable |
| clearances | supported | supported |
| defensive_duels | supported | supported |
| aerial_duels | supported | supported |
| ball_recoveries | supported | unavailable |
| carry_distance | supported | unavailable |
| xg | supported | unavailable |
| average_pass_length | supported | supported |
| average_x | supported | supported |
| average_y | supported | supported |
| median_x | supported | supported |
| median_y | supported | supported |
| x_std | supported | supported |
| y_std | supported | supported |
| average_pass_origin_x | supported | supported |
| average_pass_origin_y | supported | supported |
| average_pass_destination_x | supported | supported |
| average_pass_destination_y | supported | supported |
| pass_completion_pct | supported | supported |

`source_file` and `source_record_id` are JSON arrays for aggregated rows; individual normalized rows use scalar strings. Arrays are lineage sets, not parallel positional lists. `ingestion_timestamp` is the latest contributing local retrieval time. `transformation_version` identifies this implementation. Raw payloads preserve provider representation; detailed native schemas and row counts are in `outputs/reports/dataset_inventory.json`.

New cleaned match and player-season outputs, assist annotations, coverage fields and separate transfer-tier placeholders are documented in the [Week 6 data dictionary](week_06_data_dictionary.md).
