# Pipeline operation

For Week 8, run `python scripts/analyze_positions.py` after Week 6 preprocessing.
This separate offline command validates coverage and per-90 rates, reuses season
aggregation, and writes provider-specific feature files, quality tables and four
figures. See the [generated analysis](../outputs/reports/week8_analysis.md).

Run `python scripts/run_pipeline.py` from the repository after installation. Scope is entirely in `config/pipeline.yaml`; access metadata is in `config/sources.yaml`. Runtime retrieval times are stored in the download manifest and `source_registry_snapshot.json`, leaving the declarative registry stable.

1. Each adapter checks or downloads legitimate published files. GitHub files use pinned commits. Figshare files are checked against published MD5 and recorded SHA256. Transfermarkt uses its maintainer's published CSVs.
2. Raw files are atomically downloaded and then immutable. A changed checksum raises an error. Existing downloads are verified and reused. HTTP retries cover throttling and temporary server errors. Interrupted `.part` files can be restarted; existing completed files are not unnecessarily downloaded.
3. Normalization preserves native raw payloads where feasible. StatsBomb source lineup intervals remain in an audit table; canonical positions use chronological event evidence. Tracking and auxiliary files never enter normalized primary events.
4. Feature generation follows provider-specific definitions. The full player-match table retains short appearances, GK and unknown labels, with an eligibility flag. Interval-based position features support profiles and observed history.
5. No cross-source identity matches are silently accepted. Candidate groups are written to the unresolved report.
6. Validation verifies raw hashes and all normalized event IDs against originals, keys, exposure, intervals, coordinates, missingness and source allowlists. Reports and simple plots are generated from actual tables.
7. Week 6 preprocessing cleans existing event and Transfermarkt appearances into separate new outputs, builds competition/player/season summaries, validates totals and rates, and reports missingness by competition-season. Run only this offline stage with `python scripts/preprocess_data.py` or `python scripts/run_pipeline.py --stage preprocess`. It preserves upstream tables and raw files. See [Week 6 rules and limitations](week_06_preprocessing.md).

Individual scripts select stages. `--source` selects a provider; `--offline` skips downloads; `--force` ignores processed-stage checkpoints. Checkpoint fingerprints include Python source, YAML configuration and raw checksums. Source failures are recorded and independent providers continue; a failed primary source is not used to rebuild the research table. Unexpected errors produce a nonzero exit code. Manual sources return `manual_access_required` without breaking available sources.

Change GitHub revisions deliberately to create a new raw snapshot in a separate project/data directory. Do not overwrite a cached snapshot. For mutable Transfermarkt endpoints, preserve raw bytes and `data/interim/download_manifest.json`; the committed checksum ledger identifies the tested snapshot but cannot guarantee that an upstream mutable URL will always return those bytes.

`data/processed/provenance_manifest.csv` maps raw URL, file size, hash, retrieval time, adapter and dependent outputs. The local DuckDB database contains views over the current absolute Parquet paths; rerun reporting after moving the project. To query:

```python
import duckdb

con = duckdb.connect("data/processed/research/analytics.duckdb", read_only=True)
print(
    con.sql("SELECT source, normalized_position, count(*) FROM player_match_features GROUP BY ALL")
)
```

All production data comes from source adapters. Tests use only isolated temporary technical fixtures and run offline. `python scripts/verify_project.py` runs lint, formatting checks, tests and Git file checks and records actual results. CI uses the same lint/test commands without football downloads.
