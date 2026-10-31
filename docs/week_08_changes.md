# Week 8 deliverable manifest

## New implementation and tests

- `scripts/analyze_positions.py`: offline execution entry point.
- `src/positional_adaptability/features/per90_features.py`: source/coverage
  guards, original-label preservation, quality tables and outlier flags; reuses
  Week 6 per-90 calculation.
- `src/positional_adaptability/visualization/__init__.py` and
  `src/positional_adaptability/visualization/positional_analysis.py`: descriptive
  positional summaries, observation-level standardization and four figures.
- `src/positional_adaptability/week8.py`: input inventory/hash checks,
  reuse of season aggregation, exports and generated findings.
- `tests/test_per90_analysis.py`: 14 isolated technical-fixture test cases.
- `docs/week_08_repository_review.md` and this manifest.

Week 8 modifies `README.md`, `docs/PIPELINE.md` and `.gitignore` to document the
command and allow only its four aggregate figures to be versioned.

## Generated research artifacts

Under `data/processed/research/` (local only, excluded from Git):

- `player_per90_features.csv` / `.parquet`: all 3,785 event appearances, with
  coverage/eligibility flags; 1,993 measured StatsBomb appearances and 1,359
  eligible position comparisons from 540 distinct players.
- `player_season_per90_features.csv` / `.parquet`: 1,284 source-qualified season
  summaries, using complete totals and observed position intervals.
- `transfermarkt_per90_features.csv` / `.parquet`: 143,562 separate appearances
  with reported goals/assists rates.
- `transfermarkt_season_per90_features.csv` / `.parquet`: 13,956 separate season
  summaries, validated against their constituent appearances.
- `week8_per90_outliers.csv`: review flags with local player/match identifiers.

Under `outputs/reports/`:

- `week8_analysis.md`: findings, methods, limitations and reproduction.
- `week8_data_quality.csv`: provider/metric/cohort availability and extrema.
- `week8_dataset_inventory.csv`: inspected upstream local Parquet inventory.
- `week8_position_counts.csv` and `week8_position_summary.csv`: denominators,
  distinct players, medians, quartiles and ranges.
- `week8_metric_separation.csv` and `week8_profile_overlap.csv`: descriptive
  separation and pairwise median-profile similarity/IQR overlap.
- `week8_standardization.csv` and `week8_standardized_profiles.csv`: actual
  scaling parameters and plotted heatmap values.
- `week8_outlier_summary.csv`: reference sample sizes, fences and flag counts.
- `week8_feature_groups.json`: explicit provider-specific candidate allowlists.
- `week8_validation.json`: input hashes, alignment, arithmetic and aggregation
  checks, row counts and unchanged-input verification.
- `week8_execution_checks.json`: executed tests, lint/format and repeatability
  results, plus inspected figure/output integrity.

Under `outputs/figures/week8/`:

- `week8_positional_distribution.png`: eligible observations and distinct players.
- `week8_per90_medians.png`: six median count-rate comparisons.
- `week8_per90_boxplots.png`: six distributions with all fliers retained.
- `week8_positional_heatmap.png`: ten standardized metric profiles.

## Existing Week 6 prerequisites

The checkout contained uncommitted Week 6 work before Week 8 began. The Week 8
commit includes the following existing prerequisites unchanged so a committed
checkout contains the code and documentation it needs:

- `config/pipeline.yaml`, `scripts/preprocess_data.py`,
  `src/positional_adaptability/pipeline.py`,
  `src/positional_adaptability/reporting.py`,
  `src/positional_adaptability/processing/preprocessing.py`,
  `src/positional_adaptability/processing/preprocessing_reports.py` and
  `tests/test_preprocessing.py`.
- `docs/week_06_preprocessing.md`, `docs/week_06_data_dictionary.md`, the existing
  Week 6 links in `docs/DATA_DICTIONARY.md` and `docs/DATA_QUALITY_REPORT.md`, and
  all existing `outputs/reports/week_06_*` reports.
- The pre-existing Week 6 additions in README and pipeline documentation are
  preserved alongside the new Week 8 instructions.

Earlier pending changes to generic/Week 5 reports are preserved in the working
tree and excluded from the Week 8 commit. No upstream data is rewritten and no
Git history is rewritten. A pre-task diff/status snapshot is saved locally under
the ignored `outputs/logs/week8/` directory.
