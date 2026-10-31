# Data quality report

Generated from real processed records. Validation fails on broken keys, missing provenance, impossible minutes, overlapping intervals, raw checksum changes and source contamination.

| Check | Result |
| --- | --- |
| duplicate_player_matches | 0 |
| invalid_minutes | 0 |
| overlapping_intervals | 0 |
| unknown_player_match_positions | 1790 |
| missing_minutes | 1790 |
| eligible_for_model | 1359 |
| raw_files_sha256_verified | 170 |
| upstream_backwards_lineup_intervals | 20 |
| unknown_position_intervals | {'statsbomb': 17, 'wyscout': 1661} |
| source_contamination | False |
| synthetic_research_rows | False |
| validation_timestamp | 2026-10-24T08:17:02.085112+00:00 |
| transformation_version | 0.1.0 |

## Source event checks

```json
{
  "statsbomb": {
    "event_rows": 234637,
    "duplicate_events": 0,
    "coordinate_out_of_range": {
      "x": 0,
      "y": 0,
      "end_x": 0,
      "end_y": 0
    },
    "raw_event_ids_verified": 234637,
    "unknown_event_player": 1108,
    "invalid_xg": 0,
    "match_to_position_count_differences": {
      "passes": 0,
      "shots": 0,
      "goals": 0,
      "carries": 0,
      "interceptions": 0
    }
  },
  "wyscout": {
    "event_rows": 101759,
    "duplicate_events": 0,
    "coordinate_out_of_range": {
      "x": 0,
      "y": 1,
      "end_x": 0,
      "end_y": 1
    },
    "raw_event_ids_verified": 101759,
    "unknown_event_player": 0,
    "invalid_xg": 0
  }
}
```

Upstream backwards StatsBomb lineup intervals remain in `lineup_intervals_audit.parquet`. Canonical intervals instead follow chronological Starting XI, substitutions, dismissals, Player Off/On, tactical shifts and observed event positions. Unknown intervals remain unknown. Wyscout exact minutes are unavailable: no per-90 denominator is invented. Coordinate outliers are retained and reported, never clipped.

Missingness for every research column: `outputs/reports/missingness.csv`. Original labels, including unresolved broad roles: `POSITION_MAPPING.md`. Full machine-readable validation: `outputs/reports/data_quality.json`.

The separate [Week 6 quality report](../outputs/reports/week_06_quality.md) covers cleaned appearances, player-season aggregates and competition-season missingness after running the preprocessing stage.

Data source: **StatsBomb** (and Wyscout for the indicated comparison tables).

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)
