# Week 8 repository and data review

The working checkout was inspected before implementing Week 8. The existing Git
history ends with the Week 5 workflow/documentation; substantial Week 6 changes
were present locally but uncommitted. No Week 7 code, reports or history were
found. No Git remote was configured at review time.

## Available real datasets

| Local processed input | Unit / current rows | Playing time and analysis role |
| --- | --- | --- |
| `research/events_player_match_clean.parquet` | 3,785 player-matches: 1,995 StatsBomb, 1,790 Wyscout | StatsBomb chronological observed minutes; Wyscout minutes unavailable |
| `research/events_player_season.parquet` | 1,284 source/competition/season/player summaries | Existing complete-component aggregation; no inferred Wyscout time |
| `research/transfermarkt_player_match_clean.parquet` | 143,562 appearances | Provider-reported minutes, goals and assists; separate validation source |
| `research/transfermarkt_player_season.parquet` | 13,956 source/competition/season/player summaries | Existing totals and rates, never merged with event providers |
| `research/player_match_positions.parquet` | 4,729 position records | StatsBomb observed intervals; Wyscout generic roles remain unknown |
| `research/player_position_profiles.parquet` | 1,755 source/player/position profiles | Existing interval allocation; not a player-season table |
| `research/player_position_history.parquet` | 1,284 source/player histories | Exposure history, not a demonstrated adaptability target |
| `research/player_identity_map.parquet` | 54,581 source-qualified IDs | No accepted cross-source identity merges |

Each event provider has 64 recorded World Cup matches (StatsBomb 2022, Wyscout
2018). Provider normalized events retain raw payloads and provenance. Tracking
samples (Metrica, SkillCorner and StatsBomb 360) are available but not integrated
into the event performance matrix. Optional PFF/Kaggle data are unavailable.
Generated `outputs/reports/week8_dataset_inventory.csv` records the actual local
Parquet inventory; a minutes column alone does not certify usable minutes.

## Work already completed and reused

- `features/events.py` defines observed provider-specific event counts, available
  measurements and pass completion. The two providers have distinct definitions.
- `processing/minutes.py` reconstructs observed elapsed time and implements the
  scalar per-90 formula. `processing/preprocessing.py::derive_rates` already
  calculates rates and percentages; Week 8 calls it after coverage guards.
- Week 6 adds assists from explicit StatsBomb `pass.goal_assist` and Wyscout tag
  301 annotations; reported Transfermarkt assists remain separate.
- `processing/preprocessing.py::season_statistics` aggregates complete counts
  and minutes within source/competition/season/player, propagates missing
  components, records observed-match counts, and derives season positions from
  actual intervals. Week 8 reuses it and `validate_cleaned`.
- Existing `eligible_for_model` requires at least 30 minutes, 80% dominant
  observed position exposure, a known outfield role and registered source
  identity. It currently selects 1,359 player-match observations. Week 8 adds
  valid observed performance coverage for descriptive comparison.
- `config/positions.yaml` / `processing/positions.py` preserve GK, CB, FB_WB, DM,
  CM, AM, WINGER, FORWARD and UNKNOWN. Week 8 adds display aliases only. Original
  labels, IDs, intervals and dominant-share metadata are retained.

Previous per-90 calculations are therefore not claimed as a new Week 8 invention.
The new work is a conservative coverage layer, reproducible positional summaries,
figures, metric-level quality/outlier reporting, and an explicit feature allowlist.

## Coverage concerns identified

Two StatsBomb and four Wyscout appearances have no attributable non-shootout
events. Earlier event aggregation initialized supported counts to zero for these
empty samples. Week 8 preserves the observations and upstream files but marks
their derived performance unavailable. All 1,359 eligible appearances have
attributable events. Audited event coverage is not proof that every real action
was recorded by the provider.

Wyscout has no reliable exact minutes or precise match-position labels.
Transfermarkt has reported minutes/goals/assists but no observed position
intervals; its starting/profile labels cannot substitute for those intervals.
Progressive passes and duels won have no reviewed implementation. Legacy
`aerial_duels` counts StatsBomb aerial losses; `defensive_duels` duplicates its
tackles. These and incomplete-coordinate located-event totals are excluded from
the Week 8 recommended predictor allowlist. No missing metric is manufactured.
