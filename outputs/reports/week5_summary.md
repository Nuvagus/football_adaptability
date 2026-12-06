# Week 5: data workflow and exploratory preparation

This repository prepares observational evidence for later positional-compatibility modelling. No adaptability model has been trained.

## Source investigations and access

| Source | Status | Role |
| --- | --- | --- |
| statsbomb | processed | primary |
| wyscout | processed | primary_or_validation |
| transfermarkt | processed | validation |
| skillcorner | processed | tracking_extension |
| pff | manual_access_required | tracking_extension |
| fifa21 | manual_access_required | auxiliary_player_attributes |
| market_values | manual_access_required | auxiliary_market_data |
| metrica | processed | tracking_sample |
| last_row | excluded_research | educational_only |

## Final verification

| # | Question | Observed answer |
| --- | --- | --- |
| 1 | Successfully downloaded and processed | statsbomb, wyscout, transfermarkt, skillcorner, metrica |
| 2 | Manual access | pff, fifa21, market_values |
| 3 | Primary matches | 128 |
| 4 | Players with primary appearances | statsbomb: 680; wyscout: 604; identities are NOT deduplicated across sources |
| 5 | Primary player-match observations | 3785 |
| 6 | Seasons / competitions | statsbomb: FIFA World Cup, 2022, 2022-11-20 to 2022-12-18; wyscout: World Cup, 10078, 2018-06-14 to 2018-07-15 |
| 7 | Original labels | 71 source/label pairs; all listed in docs/POSITION_MAPPING.md |
| 8 | All labels mapped? | NO. Broad profile roles, Sweeper where encountered and absent labels remain UNKNOWN; see mapping. |
| 9 | UNKNOWN primary match labels | 1790 |
| 10 | Players observed in multiple normalized positions | 318; includes short real intervals, not proof of adaptability |
| 11 | Primary research sources | statsbomb, wyscout; only eligible rows carry defensible initial outfield labels |
| 12 | Deliberately outside primary table | Transfermarkt (validation), SkillCorner/PFF (tracking extension), Metrica (development sample), FIFA (ratings), market values (auxiliary), Last Row (educational accuracy limitations) |
| 13 | Synthetic/fabricated research rows? | NO. Every normalized primary event ID verified against downloaded originals; raw hashes verified; fixtures isolated in tests. |
| 14 | Reproducible? | YES for downloaded configuration with published endpoints/cached checksums; manual sources require lawful access; mutable Transfermarkt files require the same snapshot for byte-identical reproduction. |
| 15 | Automated tests | YES. 53 passed in 2.38s |
| 16 | Pushed to GitHub? | NO. GitHub CLI unavailable; authentication cannot be checked; local work complete |

## Datasets produced

| Dataset | Rows |
| --- | --- |
| research/events_player_match_clean.parquet | 3785 |
| research/events_player_season.parquet | 1284 |
| research/events_quarantined_matches.parquet | 0 |
| research/player_identity_map.parquet | 54581 |
| research/player_match_features.parquet | 3785 |
| research/player_match_positions.parquet | 4729 |
| research/player_position_history.parquet | 1284 |
| research/player_position_profiles.parquet | 1755 |
| research/transfermarkt_player_match_clean.parquet | 143562 |
| research/transfermarkt_player_season.parquet | 13956 |
| research/transfermarkt_quarantined_matches.parquet | 0 |
| statsbomb/events_normalized.parquet | 234637 |
| statsbomb/lineup_intervals_audit.parquet | 2958 |
| statsbomb/matches.parquet | 64 |
| statsbomb/player_match_features.parquet | 1995 |
| statsbomb/player_match_position_features.parquet | 2457 |
| statsbomb/player_match_positions.parquet | 2939 |
| statsbomb/players.parquet | 829 |
| tracking/metrica/1_away_tracking.parquet | 1595069 |
| tracking/metrica/1_events.parquet | 1745 |
| tracking/metrica/1_home_tracking.parquet | 1683320 |
| tracking/skillcorner/1874553_dynamic_events.parquet | 4915 |
| tracking/skillcorner/1874553_phases_of_play.parquet | 423 |
| tracking/skillcorner/1874553_player_tracking.parquet | 564001 |
| tracking/skillcorner/1874553_players.parquet | 36 |
| tracking/statsbomb360/3857286.parquet | 3073 |
| transfermarkt/appearances.parquet | 143562 |
| transfermarkt/clubs.parquet | 796 |
| transfermarkt/competitions.parquet | 65 |
| transfermarkt/game_lineups.parquet | 237700 |
| transfermarkt/games.parquet | 6008 |
| transfermarkt/player_match_positions.parquet | 143562 |
| transfermarkt/players.parquet | 50149 |
| wyscout/events_normalized.parquet | 101759 |
| wyscout/matches.parquet | 64 |
| wyscout/player_match_features.parquet | 1790 |
| wyscout/player_match_position_features.parquet | 1790 |
| wyscout/player_match_positions.parquet | 1790 |
| wyscout/players.parquet | 3603 |

## Methods and quality findings

Three layers preserve untouched raw files, normalized provider tables and source-qualified research features. Position intervals survive match aggregation. Observed period endings determine StatsBomb playing time; shootouts are excluded from performance features. Wyscout event definitions remain distinct and its exact minutes and match roles remain missing. No cross-source player identities are accepted automatically. Feature allowlists separate labels and metadata from predictors.

Found 20 backwards upstream StatsBomb lineup intervals; reconstructed canonical intervals from event chronology and retained the originals for audit. UNKNOWN match labels: 1790; unknown intervals by source: {'statsbomb': 17, 'wyscout': 1661}. Missingness and coordinate diagnostics are in DATA_QUALITY_REPORT.md.

## Decisions and next steps

Use the complete configured World Cup event tournaments as the first reproducible sample, a selected Transfermarkt season for validation history, and one match per tracking provider. Increase competitions via configuration after inspecting source bias. Review source-specific feature semantics, persistent positional exposure thresholds and held-out-player validation before any model training. Obtain PFF/Kaggle access if useful; establish identity links with independently verified evidence.

## Reproducibility

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python scripts/run_pipeline.py
python scripts/verify_project.py
```

Cached offline rerun: `python scripts/run_pipeline.py --offline`. Exact scope: `config/pipeline.yaml`. Machine-readable source status, checksums, configuration and package versions accompany the reports.

Data source: **StatsBomb** (and Wyscout for the indicated comparison tables).

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)
