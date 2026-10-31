# Week 6: cleaning and preprocessing

## Audit before changing the pipeline (24 October 2026)

The repository was inspected before implementation: configuration, source adapters,
processing and feature functions, validation/reporting, scripts, tests, notebooks,
documentation, raw file headers/archive members and all 33 local Parquet schemas.
The existing Python 3.13 environment has pandas 2.3.3 and PyArrow 26.0.0.

The checkout differs from the proposed project history. Its configured event scope
is StatsBomb World Cup 2022 (64 matches, 234,637 events, 1,995 player-match rows)
and Wyscout World Cup 2018 (64 matches, 101,759 events, 1,790 player-match rows).
The research table has 3,785 rows, 99 columns and 1,284 source-qualified players.
There are no exact duplicates in that table. All Wyscout appearance minutes and
dominant match positions are unavailable; 1,359 StatsBomb rows meet the existing
30-minute, 80%-dominant-position, outfield eligibility rules.

Transfermarkt contains 50,149 player profiles and 143,562 appearances in 6,008
games for provider season 2022, plus lineups, competitions and clubs. Appearance
goals, assists and minutes are complete; there are no duplicate appearance keys
or negative minutes. Game dates span 2022-06-21 through 2024-02-25, so the season
code must not be replaced by match calendar year. Club IDs in appearances are
integers while event-source IDs are strings. Current club/profile metadata is a
snapshot and must not be joined as historical predictors.

The identity map has 54,581 source-qualified identities and zero accepted
cross-source links. Name candidates are for manual review only. No Sofascore
adapter, observations or identity links exist here. No 12-league selection,
2017-2024 Sofascore panel, UEFA 2026 ranking configuration, transfer table or
three-tier thresholds were found. These cannot be reconstructed by guessing.

Position normalization already uses `config/positions.yaml`; broad Wyscout roles
remain UNKNOWN. Event season IDs are opaque provider identifiers (StatsBomb 106,
Wyscout 10078); competition names differ across providers. The source namespace
must be retained when normalizing identifiers. Transfermarkt provides basic
appearance statistics but no passing/defensive event features. Wyscout lacks
carries, carry distance, xG, pressures, blocks and ball recoveries in the current
adapter. Existing missingness reports are source-wide, not competition-season
reports. Raw Wyscout archives contain additional competitions, but they are
outside the configured normalized scope; expanding collection is separate work.

Tracking samples (SkillCorner, Metrica, StatsBomb 360) stay separate. Optional PFF
and Kaggle observations are absent. Raw data and its provenance/checksum ledger
already exist. Existing event processing preserves unsupported values as null,
reconstructs StatsBomb minutes and excludes shootouts. Twenty backwards raw
lineup intervals remain in an audit table. They are not used as denominators.

## Implementation decision

Extend the existing pandas workflow with an offline preprocessing stage. Preserve
the input tables and create cleaned match-level tables and source/competition/
season/player summaries. Keep Transfermarkt validation outputs separate from
event research. Quarantine ambiguous records, retain useful incomplete records,
report missingness by feature and competition-season, and use the existing
eligibility thresholds. Do not invent tier rules or an adaptability target.

## Running the implemented stage

From the repository root, using the existing environment:

```powershell
.venv\Scripts\python.exe scripts\preprocess_data.py
```

This command uses local normalized data only and checks all 170 registered raw
file hashes. It is also available as `scripts/run_pipeline.py --stage preprocess`
and runs at the end of the full pipeline. For a full cached rebuild use
`scripts/run_pipeline.py --offline`. No new dependency or downloaded dataset is
needed. `config/pipeline.yaml` contains the Week 6 version, explicit tournament
season mapping, unavailable-tier status and the existing model eligibility rules.

The stage reuses the existing `Store`/provenance writer, position taxonomy,
`normalized_name`, `per90`, `lineage`, `summarize_position` and event metric names.
It writes new files under `data/processed/research`; upstream source tables and
raw files are inputs. Detailed input schemas, hashes and null counts are in
`outputs/reports/week_06_input_inventory.json` and `week_06_input_missingness.csv`.

## Cleaning rules and missing values

- Remove identical rows. Normalize IDs to nullable strings and strip whitespace
  while preserving leading zeroes. Preserve source IDs and lineage, and construct
  source-qualified player, competition and season keys.
- Quarantine every variant of a conflicting player-match key, conflicting match
  context, missing essential ID/provenance, invalid date/season, generated origin,
  or impossible minutes. Do not select an arbitrary winner. Ambiguous reference
  tables fail before a join can multiply observations.
- Convert measurements to numeric values. Negative, infinite, malformed or
  fractional event counts become missing, with original values recorded in
  `week_06_cleaning_issues.csv`. Check subset relationships such as completions
  not exceeding attempts. Invalid minutes quarantine a record instead of
  becoming a per-90 denominator. Transfermarkt's conventional reported minutes
  have a 120-minute cap; StatsBomb uses each observed match duration including
  stoppage time. No threshold is applied to legitimate high per-90 values.
- Preserve recognized positions using the existing taxonomy; invalid labels
  become UNKNOWN. Transfermarkt starting labels remain reported positions, not
  reconstructed interval exposure. Generic profile labels are never substituted
  for observed match positions.
- Do not impute. Missing and unsupported statistics remain null. A measured zero
  stays zero. Zero-denominator ratios are null. A season total is null if any
  contributing appearance is missing that metric; `_observed_matches` reports
  the available coverage, and the underlying match rows retain measured values.
- Keep every otherwise valid appearance, including short appearances,
  goalkeepers and incomplete sources. `eligible_for_model` requires the existing
  minimum 30 minutes, at least 80% in one known observed match position, an
  outfield role, a primary event source and a registered source identity.
  Exclusion reasons are explicit and nonexclusive. No new arbitrary season
  exposure threshold or league-size filter is introduced.

Wyscout season 10078 is explicitly labeled 2018, while its native ID survives.
StatsBomb season 106 is explicitly labeled 2022. Transfermarkt provider season
2022 remains 2022, including 123 appearances in five games dated in 2024. These
are flagged for review rather than reassigned to a guessed season. The
competition catalogue lacks names for POCP, CGB and KLUB (2,101 appearances);
their native competition IDs and measurements remain available. League and cup
IDs stay separate. One event player-season has name variants and 288
Transfermarkt player-seasons contain multiple teams; both are diagnostic fields,
not reasons for automatic identity merges or removal.

## Features and output sizes

Each season row is **source × competition × provider season × player**, pooling
the player's observed teams within that competition/season and listing their
IDs. It is an observed-sample summary, not a claim of complete career coverage.

| Output in `data/processed/research/` | Rows | Columns |
| --- | ---: | ---: |
| `events_player_match_clean.parquet` | 3,785 | 117 |
| `events_player_season.parquet` | 1,284 | 127 |
| `transfermarkt_player_match_clean.parquet` | 143,562 | 122 |
| `transfermarkt_player_season.parquet` | 13,956 | 127 |
| `events_quarantined_matches.parquet` | 0 | Audit schema |
| `transfermarkt_quarantined_matches.parquet` | 0 | Audit schema |

Event data contains 680 StatsBomb and 604 Wyscout source identities. Transfermarkt
has 7,222 players appearing across 41 competitions in the normalized scope.
These source counts cannot be added as a count of distinct people. No exact
duplicates, invalid-cell corrections or quarantines were required in this local
snapshot. **1,359 event player-match observations pass the position-model rule.**

Observed metrics include goals, assists, passes, completed passes, defensive and
offensive event counts, xG and carry distance where supported. New assists use
the actual StatsBomb `pass.goal_assist` flag (110 annotations) and Wyscout tag 301
(89 annotations), excluding shootouts. Two StatsBomb and four Wyscout appearances
without attributable non-shootout events retain missing assists. Transfermarkt
retains its reported goals, assists and minutes (13,054 goals and 10,126 assists).
No event-only statistics are supplied for Transfermarkt.

Derived fields include appearance/start counts, per-90 metrics, pass completion
percentage, observed teams, first/last match dates, coverage counts and actual
season position exposure. Per-90 uses the **ratio of season totals**, never the
average of match rates. Positional exposure uses the existing observed intervals,
not all minutes assigned to a dominant match label. Continuous match means and
medians remain at match level; they are not misrepresented as pooled season
measurements. Convenient season CSVs omit the bulky lineage arrays; canonical
Parquet outputs retain them. See [the short dictionary](week_06_data_dictionary.md)
and the generated per-column dictionary in `outputs/reports/`.

## Reports and validation

[The generated quality report](../outputs/reports/week_06_quality.md) and its JSON
counterpart contain actual counts, exclusions and validation results.
`week_06_missingness_by_competition_season.csv` reports every feature's missing
count and percentage by source/competition/season, including groups with missing
competition names. `week_06_feature_availability.csv` identifies complete,
partial and unavailable measurements without dropping smaller competitions.
`week_06_feature_groups.json` separates observed metrics, derived rates and fields
that must not enter predictors.

The automated suite covers duplicate/conflicting records, essential identifiers,
reference/identity joins, malformed values, negative minutes, valid positions,
explicit assist annotations, shootout exclusion, season mapping, cross-season
isolation, weighted rates, missing components and unavailable tier labels.
The stage itself validates all resulting rows and reconciles season totals to
their own matches. Existing lint, formatting, tests and Git-file checks run via
`scripts/verify_project.py`; actual results are recorded in
`outputs/reports/verification.json`.

In this restricted Windows session, existing pytest temporary/cache directories
were not writable. Tests were run with `PYTEST_ADDOPTS` set to
`-p no:cacheprovider --basetemp=outputs/logs/pytest-<unique-run-id>`; all temporary
technical fixtures remain outside research data and are ignored by Git.

The full cached pipeline (`scripts/run_pipeline.py --offline`) completed with
exit code 0. Final code checks passed: **55 tests**, Ruff lint and formatting,
and the existing Git-file checks. The repeatability check is recorded separately
in `outputs/reports/week_06_reproduction_check.json`; it compares output bytes,
checks raw files against the immutable ledger, and checks all upstream Parquet
tables against the preprocessing input inventory. The executed rerun produced
**17 byte-identical dataset/report files**, with all **170 raw files** and
**33 upstream Parquet tables** unchanged.

Implementation files are `scripts/preprocess_data.py`,
`src/positional_adaptability/processing/preprocessing.py`,
`src/positional_adaptability/processing/preprocessing_reports.py`, and
`tests/test_preprocessing.py`. Integration updates are in `pipeline.py`,
`reporting.py` and `config/pipeline.yaml`. README, pipeline documentation, the
existing dictionary/quality-report links and the two Week 6 documents were
updated. Reports named `outputs/reports/week_06_*` are generated; the full cached
run also refreshed existing inventories, source status/checksum reports and the
Week 5 summary. Raw and processed data remain ignored by Git; no commit or push
was performed.

## Remaining limitations and leakage prevention

The raw Transfermarkt games snapshot includes more seasons, including 2017-2024;
only provider season 2022 was normalized by the existing configuration. This
week preserves that explicit scope. Expanding it requires normalizing and
re-auditing those source records. The requested matched Sofascore/Transfermarkt
12-league panel is not present and has not been claimed as completed.

There is no UEFA 2026 ranking snapshot, association-to-tier mapping, threshold
definition, transfer observation date or outcome horizon. Consequently
`transfer_destination_tier` is always null with an explanatory status. No
rankings, thresholds or future destinations are guessed. A player's multiple
observed positions is a descriptive exposure flag, **not** an adaptability
success label and **not** a transfer tier.

The 54,581-entry identity registry has no accepted cross-source links; exact
source/player membership is verified, names are never join keys. Wyscout's
minutes/per-90 and precise match positions remain unavailable. Event definitions
vary across sources; source-dependent feature selection is needed before a
model matrix can be constructed. Feature availability is descriptive, not a
data-driven imputer or automatic predictor selection fitted on future outcomes.

Season features are available only after `last_match_date`. Do not use a final
season summary to predict an earlier match in that season. Group/time splits,
training-fold-only imputation if justified, an independently defined target and
sensitivity to exposure thresholds remain future experiment work. No current
club, market value, full-career positional history or later player season is
joined as a historical performance predictor.
