# Week 9 repository and data review

The review covered the repository tree, Git history/status, configuration and CI,
ingestion/source roles, minute/position reconstruction, event and season feature
workflows, Week 6 cleaning, Week 8 analysis, existing tests, documentation/notebooks
and available generated outputs. The prior commit is `2e1459b` (Week 8).
No separate Week 7 implementation or outputs were found. No AGENTS.md was found
in the repository or the checked ancestor directories.

## Existing architecture and reuse decisions

- `pipeline.py` and source adapters acquire/normalize real observations. The Week 9
  stage is offline and separate, like `week8.py`; no source acquisition changes
  are required. Tracking/360 extensions remain separate. Optional PFF/Kaggle
  datasets have no local training panel; Last Row remains excluded.
- `processing/statsbomb_intervals.py`, `minutes.py`, `positions.py` and
  `config/positions.yaml` establish observed roles, elapsed exposure and taxonomy.
  The label is the dominant role from actual intervals, not a profile role or a
  position inferred from another player. The existing interval audit retains
  source chronology anomalies. Week 9 checks training labels against intervals.
- Week 6 `clean_matches`, `derive_rates` and `season_statistics` preserve provider
  separation, missing components, identities and source lineage. Their cleaned
  player-match output is the new stage's input. Season aggregates are not used
  to predict earlier appearances. Upstream eligibility requires 30 minutes,
  at least 80% dominant observed position exposure, known outfield role and identity.
- Week 8 `event_coverage` and `prepare_per90` are reused directly. Counts/rates
  require audited matches and attributable player events. Their 23 count-rate
  candidates, xG/carry-distance rates and completion percentage supply 26 features.
  Four existing event-coordinate summaries (`average_x`, `average_y`, `x_std`,
  `y_std`) add spatial information after inspecting their event-level definitions.
- Legacy aerial-duel counts represent aerial losses, defensive duels duplicate
  tackles, and located-event totals can omit unlocated events. These remain
  excluded. Progressive passes, duels won and off-ball indicators have no reviewed
  implementation here and are not invented. Coordinate distance is not metres.
- Week 8 positional summaries, heatmaps, outlier fences and standardization are
  descriptive whole-cohort outputs. Their fitted transformations do not enter
  model preprocessing or feature selection. Notebook outputs are exploratory,
  not evaluated predictions or adaptation labels.

## Verified local datasets

| Dataset | Rows | Decision |
| --- | --- | --- |
| Cleaned event player-match table | 3,785 (1,995 StatsBomb; 1,790 Wyscout) | Primary starting point |
| Week 8 per-90 event table | 3,785 | Confirms coverage/eligibility; functions reused rather than trusting a potentially stale derivative |
| Cleaned event player-season table | 1,284 | Not used for same-match classification |
| Cleaned Transfermarkt appearances | 143,562 | Separate validation source; no observed interval role |
| Transfermarkt player-season summaries | 13,956 | Separate, not pooled |
| Research position intervals | 4,729 | Verify observed labels/exposure |
| Source/player/position profiles | 1,755 | Exposure/performance summaries, not adaptation outcomes |
| Position histories | 1,284 | Observed experience, not evidence of success |
| Source-qualified identity map | 54,581 | No forced cross-provider identity links |

The event table has 680 StatsBomb and 604 Wyscout players. Only StatsBomb supplies
the required exact exposure, fine-grained observed match roles and reviewed features.
Eligibility selects 1,359 observations from 540 players across 64 World Cup 2022
matches. The seven classes have 53–299 appearances and 35–112 distinct players
within each class; player counts overlap across classes. There is one missing
cell among the 30 selected features (pass completion with no attempted passes).
Wyscout's per-90 values remain unavailable. No artificial observations are added.

`outputs/reports/week9/dataset_inventory.csv` records every available local processed
Parquet table's row/column count. `feature_inventory.csv` records every training
input field and its inclusion/exclusion and missingness by partition.

## Baseline verification and preservation

The original test suite contains 69 passing cases. A first default pytest invocation
reported 65 passes and four setup errors because the Windows sandbox could not
access an existing global pytest temporary directory; cache writes were also denied.
All 69 passed with `-p no:cacheprovider --basetemp outputs/logs/week9-baseline-tests`.
This was a local permissions issue, not a data or test assertion failure.

Scikit-learn was absent. It and its required dependencies were installed into the
existing project virtual environment; exact installed versions are recorded in
`requirements-lock.txt`. Existing pandas/NumPy/matplotlib/Parquet tools are reused.
The configured CI remains offline and runs lint, formatting and all fixture tests.
No live football download is needed for tests.

Seven generic reports were modified before Week 9: `data_quality.json`,
`dataset_inventory.json`, `missingness_by_dataset.json`, `source_checksums.csv`,
`source_status.json`, `verification.json`, and `week5_summary.md`. They are preserved
and excluded from the Week 9 commit. The new `verify_week9.py` writes a separate
report. Upstream football inputs are hash-checked and remain unchanged.

Git is on `main`; no remote was configured when this task began. Publication status
must be reported from actual Git command results, never inferred from local success.
