# Predicting Positional Adaptability in Football

Can observed player performance help estimate suitability for alternative playing positions?

This university research repository acquires real football data, normalizes provider schemas and trains initial classifiers of **observed match positions**. It does not claim to validate positional adaptability. Source measurements remain unchanged; missing model inputs are imputed using training data only.

## Project status

The first reproducible scope is the complete StatsBomb men's World Cup 2022 and Wyscout men's World Cup 2018 event tournaments, published Transfermarkt metadata with 2022-season validation history, and one real match each from SkillCorner and Metrica. This is an intentionally bounded first dataset, not every match in each provider's archive.

Actual counts, access outcomes and the answers to all 16 verification questions are in [the Week 5 report](outputs/reports/week5_summary.md). Test and publication results are recorded in [verification.json](outputs/reports/verification.json). The [quality report](docs/DATA_QUALITY_REPORT.md) documents source problems rather than hiding them.

## Data sources

| Source | Purpose | Access |
|---|---|---|
| [StatsBomb](https://github.com/statsbomb/open-data) | Primary events and observed position intervals | Official GitHub, pinned revision |
| [Wyscout](https://figshare.com/collections/Soccer_match_event_dataset/4415000) | Secondary event comparison | Official figshare collection |
| [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets) | Metadata and position validation | Maintainer-published CSVs; no scraping |
| [SkillCorner](https://github.com/SkillCorner/opendata) | Tracking extension | Official repository and Git LFS |
| [PFF FC](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data) | Optional tracking/event extension | Manual request form |
| [FIFA 21](https://www.kaggle.com/datasets/stefanoleone992/fifa-21-complete-player-dataset) | Auxiliary game attributes | Authenticated Kaggle API or manual |
| [Market values](https://www.kaggle.com/datasets/aricht1995/european-football-market-values) | Auxiliary metadata | Authenticated Kaggle API or manual; licence listed Unknown |
| [Metrica](https://github.com/metrica-sports/sample-data) | Tracking architecture development | Official anonymized sample |
| [Last Row](https://github.com/Friends-of-Tracking-Data-FoTD/Last-Row) | Reference only; excluded from research | README inspected; observations disabled |

See [source comparison and licence evidence](docs/DATA_SOURCES.md) and [the source registry](config/sources.yaml).

## Dataset architecture

1. `data/raw/`: unchanged downloaded files, with URL, size, SHA256 and retrieval time. Never committed.
2. `data/processed/<source>/`: normalized provider tables and retained original payloads; tracking lives under `data/processed/tracking/`.
3. `data/processed/research/`: source-qualified player-match features, interval-aware player-position profiles and positional history.

`data/interim/` holds download manifests and restart checkpoints. Parquet is the exchange format. A generated DuckDB database exposes views over the research Parquet files. The database is local and regenerated after moving the repository.

## Position taxonomy

`GK`, `CB`, `FB_WB`, `DM`, `CM`, `AM`, `WINGER`, `FORWARD`, plus `UNKNOWN`.

Original labels/IDs are retained. Broad roles such as “Defender” cannot identify an eight-class position. A generic player role or bench label is not an observed match position. [Every encountered label and mapping](docs/POSITION_MAPPING.md) is reported. Goalkeepers stay in the data, but the initial outfield eligibility flag excludes them.

## Installation

Python 3.11+ is supported; the recorded environment uses Python 3.13. Run from this repository:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the exact tested dependency versions:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

On Linux/macOS activate with `source .venv/bin/activate`. If PowerShell activation is disabled, run `.venv\Scripts\python.exe` directly. Dependencies are conventional pandas, NumPy, PyArrow, requests, DuckDB and matplotlib; notebooks are optional readers of generated data.

## Running the pipeline

```powershell
python scripts/run_pipeline.py
```

The command checks sources, downloads/cache-verifies raw files, normalizes source tables, reconstructs positions and playing time, computes supported features, aggregates research datasets, validates provenance and produces reports/plots. Manual-access sources are reported and skipped without blocking other sources. Unexpected failures are logged and produce a nonzero exit status.

```powershell
python scripts/download_data.py --source statsbomb
python scripts/build_interim.py --source statsbomb
python scripts/build_features.py --source statsbomb
python scripts/build_research_dataset.py
python scripts/validate_data.py
python scripts/run_pipeline.py --offline
python scripts/verify_project.py
python scripts/preprocess_data.py
```

Week 6 adds an offline cleaning stage over the existing local tables. It produces
3,785 cleaned event appearances and 1,284 event player-season summaries, plus
143,562 Transfermarkt validation appearances and 13,956 player-season summaries.
The existing position-label rule selects 1,359 event appearances. See the
[Week 6 methodology](docs/week_06_preprocessing.md),
[quality report](outputs/reports/week_06_quality.md) and
[data dictionary](docs/week_06_data_dictionary.md). The full pipeline runs this
stage automatically; `scripts/preprocess_data.py` reruns it without downloads.
This checkout contains no matched Sofascore panel or UEFA tier configuration;
transfer destination tiers remain unset.

`--force` rebuilds processed stages, never raw downloads. Edit [pipeline.yaml](config/pipeline.yaml) to change coverage and eligibility thresholds. The Wyscout download includes the full published archive; only its configured `World_Cup` member is normalized. Transfermarkt downloads the six configured published tables and filters match history to its provider season `2022`. Other seasons remain untouched in raw files.

## Week 8 positional analysis

Run `python scripts/analyze_positions.py` after the existing Week 6 preprocessing.
This offline stage validates per-90 coverage, reuses season aggregation, keeps
providers separate, and produces four positional figures plus quality tables.
See the [repository review](docs/week_08_repository_review.md) and
[generated findings](outputs/reports/week8_analysis.md) for actual counts,
metric definitions, missingness and limits. CSV/Parquet derivatives are local
under `data/processed/research/*per90_features.*`; the report and aggregate
figures are versioned. This Week 8 stage itself introduces no ML models.

## Week 9 initial position classifiers

With the local Week 6 cleaned data available, install the updated dependencies and run:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python scripts/train_models.py
python scripts/verify_week9.py --reproduce
```

The offline workflow reuses Week 8 coverage/per-90 functions and trains a majority
DummyClassifier, scaled logistic regression and random forest. It uses 1,359
StatsBomb player-match observations from 540 players, seven outfield classes and
30 reviewed predictors. The 1,087 training and 272 test observations have no shared
players; five-fold grouped validation uses only the training partition. Imputation,
scaling and class weighting are fitted within each training fold.

| Model | Test accuracy | Balanced accuracy | Macro F1 |
| --- | --- | --- | --- |
| Dummy | 0.2206 | 0.1429 | 0.0516 |
| Logistic regression | 0.7500 | 0.6707 | 0.6512 |
| Random forest | 0.7904 | 0.6393 | 0.6227 |

Logistic regression leads on macro F1; the forest has zero CM test recall despite
higher overall accuracy. These are same-tournament, unseen-player results. Matches
are shared across partitions. Uncalibrated class probabilities are not evidence
that a player would succeed in an alternative position.

See the [technical report and Week 10 priorities](outputs/reports/week9/technical_report.md),
[university progress report](docs/week_09_progress_report.md),
[repository review](docs/week_09_repository_review.md) and
[actual execution checks](outputs/reports/week9/execution_checks.json).
Aggregate metrics, feature inventory, data quality, split audit and configuration
are in `outputs/reports/week9/`; four figures are in `outputs/figures/week9/`.
Three fitted Pipelines are available locally in `outputs/models/week9/`.
These Week 9 model binaries and row-level data remain outside Git.
The command regenerates them from the verified snapshot. The Week 10 deployment
snapshot described below is included separately for the Streamlit application.
Settings are in [modeling.yaml](config/modeling.yaml); [pipeline documentation](docs/PIPELINE.md)
describes artifacts, model loading and reproduction.

## Week 10 interactive application and model tuning

The **Football Positional Adaptability Analyzer** is a local Streamlit/Plotly
dashboard with searchable real players, match-specific predictions, two model
choices, numerical position comparisons, Logistic Regression contributions,
optional two-player comparison, and a model performance page.

From the repository directory, on Windows PowerShell:

```powershell
# Create the environment only if it does not already exist.
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps

# The committed Week 10 snapshot is ready to load; training is optional.
.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501**. With the environment activated, the equivalent
launch command is `streamlit run app.py`. A fresh clone contains the verified
Week 10 models, observations and reports needed by the dashboard.
To rebuild the models, first follow the data acquisition/preprocessing steps above
and then run `python scripts/tune_models.py`. `python scripts/run_pipeline.py --offline`
only works when the raw downloads are already cached; omit `--offline` to acquire
the configured real sources. No sample football results are substituted.

Training typically takes roughly one to two minutes on the verified machine;
hardware affects runtime. Run it once, then launch the app as often as needed.
Selecting players never retrains models. Configuration is in `config/tuning.yaml`.
Use the reload button after deliberately rebuilding artifacts.

The models consume **one eligible player-match**, not a season aggregate. The
same fitted imputation/scaling pipelines are used during training and inference.
Seven observed outfield categories are ranked by `predict_proba`. These scores
describe association with observed positions, **not a validated chance of
successful positional adaptation**. Alternative rankings can contain low scores.

On the retained 272-appearance player holdout, raw tuned Logistic Regression
achieved accuracy **0.7610**, macro F1 **0.6562**; raw tuned Random Forest achieved
**0.8015 / 0.6869**. Training-only probability selection retains raw Logistic
Regression and sigmoid-calibrated Random Forest (**0.7941 / 0.6551** on that same
holdout). The dashboard shows both tuned variants and Week 9 baselines. Calibration
is a tradeoff, not a claim that every metric improves.

```powershell
.venv\Scripts\python.exe scripts/verify_week10.py --reproduce
.venv\Scripts\python.exe scripts/plot_week10.py
```

The verification command runs the fixture tests, lint/format checks, actual model
reload/inference checks, Streamlit interaction tests and local HTTP startup. The
optional `--reproduce` repeats tuning in an isolated output folder and compares
saved models, observations, predictions and evaluation results. Timing columns
are excluded from equality checks. It writes `outputs/reports/week10/execution_checks.json`.

Artifacts are in `outputs/models/week10/` (versioned deployment models, observations,
references and row-level predictions) and `outputs/reports/week10/` (versioned
aggregate evaluations and provenance). Only trusted locally generated joblib
artifacts may be loaded; dependency and checksum checks detect mismatches.
The deployment includes only the 12 model-directory files listed in
`outputs/reports/week10/artifact_manifest.json` (about 9.55 MiB). Fitted models
can retain training measurements, and the snapshot includes individual player-match
observations; these artifacts retain the source data terms and are not MIT-licensed
project code. Raw downloads and the full processed research datasets remain local.
`.gitattributes` preserves the snapshot's exact bytes across operating systems so
the manifest checksums remain valid on Streamlit's Linux servers.
The app does not require a database, API key, remote service or frontend build.

See the [technical report](docs/WEEK_10_REPORT.md), [five-minute demo guide](docs/DEMO_GUIDE.md),
[university progress summary](docs/WEEK_10_PROGRESS_REPORT.md), and
[repository review](docs/week_10_repository_review.md).

## Deploy to Streamlit Community Cloud

The repository root is the contents of `football-positional-adaptability`; the
entrypoint is `app.py`, without an extra enclosing directory.

1. Open [Deploy this dashboard](https://share.streamlit.io/deploy?repository=Nuvagus%2Ffootball_adaptability&branch=main&mainModule=app.py)
   and sign in with GitHub. The link pre-fills the repository, branch and entrypoint.
2. Select **Create app**, then use repository **Nuvagus/football_adaptability**,
   branch **main**, and main file path **app.py**.
3. In **Advanced settings**, choose **Python 3.13**, matching the saved models.
   This application needs no secrets.
4. Deploy. The root `requirements.txt` installs the locked dependency versions
   and the local package. The app loads the included snapshot without training
   or downloading the original tournaments.

See the [official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
If the artifact or dependency checks fail, restore a matching model/report snapshot
and `requirements-lock.txt`; do not bypass the checks. Regenerating models can change
the versioned snapshot, so review those files before publishing an update.

## Final report figures

Generate the seven report panels, numerical evidence, interpretations and delivery
ZIP from the existing real data and fitted models:

```powershell
.venv\Scripts\python.exe scripts/generate_report_figures.py
```

Outputs are in `outputs/report_figures/` and `outputs/report_figures.zip`.
The workflow checks the original cohort/split/predictions, uses 30 holdout
permutations per input and model, exports publication-sized 300 DPI PNG/vector
PDF figures, and captures the actual local application with Chrome or Edge.
It distinguishes the historical raw model scores from the app's calibrated RF.
See [report figure methods, validation and exact reproduction commands](docs/REPORT_FIGURES.md).

## Output datasets

| Research output | Unit and meaning |
|---|---|
| `player_match_features.parquet` | One real source/player/match; all appearances retained; eligibility flag provided |
| `player_match_positions.parquet` | Observed position intervals, with source-specific metadata and unknowns |
| `player_position_profiles.parquet` | Player × position within a source; performance and minutes allocated using intervals |
| `player_position_history.parquet` | Observed positions, minutes, first/last dates and multi-position flag |
| `player_identity_map.parquet` | Namespaced source identities; no forced cross-source matches |

Source-level `player_match_position_features.parquet` supports interval-aware aggregation. Raw StatsBomb lineup intervals with invalid chronology are retained in `lineup_intervals_audit.parquet`; canonical time is reconstructed from observed events. Wyscout exact minutes and match roles are not supplied reliably enough for this taxonomy, so its per-90 features remain null and its rows are ineligible for the initial supervised model.

Use [feature_groups.json](config/feature_groups.json) as an explicit predictor allowlist. Positions, identities, listed FIFA positions and market values are not performance features. [The data dictionary](docs/DATA_DICTIONARY.md) defines measurement units and provider differences.

## Data licences / attribution

Project code is MIT licensed. Third-party data retains its own terms; the project licence does not relicense it. StatsBomb requires attribution and its logo with published analysis; its custom agreement also restricts redistribution and commercial exploitation and requests registration of interest. Read the linked source agreement before reuse. This repository includes code, aggregate research summaries and the limited Week 10 deployment snapshot described above. Raw provider downloads and the full processed research datasets are excluded.

Data source: **StatsBomb**.

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

Wyscout: cite Pappalardo et al. (2019), *A public data set of spatio-temporal match events in soccer competitions*, [DOI: 10.1038/s41597-019-0247-7](https://doi.org/10.1038/s41597-019-0247-7), and the [CC BY 4.0 collection](https://doi.org/10.6084/m9.figshare.c.4415000). Credit Transfermarkt dataset maintainer dcaribou, SkillCorner and Metrica Sports for their respective data. All inspected licence statements are recorded in the source registry; Unknown is not treated as permission.

## Data availability limitations

PFF needs the provider request form: [exact steps and expected files](docs/manual_data/PFF.md). Kaggle credentials were absent during initial setup: [official API/manual instructions](docs/manual_data/KAGGLE.md). Optional adapters ingest legally provided native files with provenance, but do not guess uninspected football semantics. Last Row is excluded because its author documents incomplete player coverage and inadequate research accuracy.

## Reproducibility

Pinned GitHub revisions, source archive identifiers, checksum manifests, package versions and the explicit scope record the run. Public endpoints can change or disappear; preserve the local raw snapshot. Transfermarkt's published endpoint is mutable, so its checksum ledger identifies this exact download. Retrieval timestamps naturally differ on a new machine; football values should agree for the same bytes/configuration. CI runs lint/tests without downloading football data.

## Current limitations

These are selected men's tournaments and a small tracking sample, with substantial selection and provider bias. Counts with similar names can represent different events. Coordinate units are not metres; zone rectangles are operational proxies. Per-90 statistics can be noisy in short appearances. Match labels reduce multiple observed positions to a dominant role; profiles instead retain interval allocations. Playing several positions does not establish success in them. See [methodology](docs/METHODOLOGY.md) and [limitations](docs/LIMITATIONS.md).

## GitHub publication

The project is hosted at [Nuvagus/football_adaptability](https://github.com/Nuvagus/football_adaptability).
From this repository, publish reviewed updates with:

```powershell
git add .
git diff --cached --stat
git commit -m "Update football dashboard"
git push origin main
```

The `origin` URL is `https://github.com/Nuvagus/football_adaptability.git`.
Never place tokens in repository files or command arguments.
