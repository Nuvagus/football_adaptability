# Pipeline operation

## Week 9 training and evaluation

Run `python scripts/train_models.py` after Week 6 preprocessing. Week 8 functions
are reused directly, so the Week 8 command need not be rerun. Required inputs are
`data/processed/research/events_player_match_clean.parquet`,
`data/processed/research/player_match_positions.parquet`, the normalized events for
each included event provider, and `config/pipeline.yaml`, `config/positions.yaml`,
`config/modeling.yaml`. Missing inputs produce an actionable error. This command
performs no downloads and does not rewrite upstream files or generic reports.

The input is sorted by source/match/player. Coverage guards recompute per-90 rates
using existing functions; eligible observed labels, dominant shares and minutes
are cross-checked against intervals. A fixed predictor allowlist excludes identity,
position labels and eligibility/exposure metadata. Insufficient class-player counts
or missing classes in a split raise an error; the workflow never silently merges
or drops classes. Default settings retain seven outfield classes.

The first of five seeded StratifiedGroupKFold folds is the holdout, approximately
20% of rows. Five-fold grouped validation uses the remaining training players.
Every fit clones a Pipeline containing median imputation, training-only scaling
for logistic regression, and the classifier. All-missing fitting columns are dropped;
no test statistic affects preprocessing. Models are saved after fitting only the
training partition. `config/modeling.yaml` contains initial settings for Week 10
experiments; use only training validation for tuning.

| Location | Contents | Git policy |
| --- | --- | --- |
| `outputs/reports/week9/` | Test/CV/per-class metrics, confusion CSVs, class/fold support, every-column feature inventory, dataset inventory, quality, split integrity, code/input hashes, versions, artifact hashes, technical report | Versioned aggregates |
| `outputs/figures/week9/` | Performance comparison, confusion matrices, class distribution, coefficient/tree importance | Versioned PNGs |
| `outputs/models/week9/` | `dummy.joblib`, `logistic_regression.joblib`, `random_forest.joblib` | Local only; fitted trees can retain training values |
| `data/processed/research/week9/` | Unimputed feature matrix, target, player-group split/CV manifest, eligibility exclusions, held-out predictions/probabilities | Local provider-derived records |

To inspect a local fitted model using the recorded dependency versions:

```python
import joblib
import pandas as pd
from positional_adaptability.core import ROOT
from positional_adaptability.modeling.data import FEATURES

model = joblib.load(ROOT / "outputs/models/week9/logistic_regression.joblib")
data = pd.read_parquet(ROOT / "data/processed/research/week9/training_dataset.parquet")
test = data.loc[data.partition.eq("test"), FEATURES]
predicted_positions = model.predict(test)
class_probabilities = model.predict_proba(test)  # column order: model.classes_
```

Only load trusted serialized models. These probabilities are uncalibrated relative
observed-position resemblance, not validated suitability or adaptation success.
Raw source measurements stay missing even when the model imputes its input.

`python scripts/train_models.py --output-root outputs/logs/week9/manual-reproduction`
writes an independent run, including row-level files under that root's `local/week9/`.
`python scripts/verify_week9.py --reproduce` runs repository-wide lint, formatting and
tests; reloads models to recalculate predictions/metrics; checks input/code hashes;
and repeats the real-data workflow in an isolated output directory. It compares
all generated report, figure, model and local data bytes and records actual results
in `outputs/reports/week9/execution_checks.json`. It uses a unique project-local
pytest temporary directory and disables the cache plugin to avoid existing Windows
temp/cache access restrictions. It preserves the earlier `verification.json`.

See the [technical findings](../outputs/reports/week9/technical_report.md) for class
imbalance, shared-match limitations and the difference between classification and
adaptability, and [the progress report](week_09_progress_report.md).

## Existing data and analysis stages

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
