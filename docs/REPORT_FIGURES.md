# Final research report figures

Run the dedicated offline entry point from the repository root, using the existing
locked environment and real local data/model artifacts:

```powershell
.venv\Scripts\python.exe scripts/generate_report_figures.py
```

This executes the complete audit, computes 30 permutations per input/model with
seed 42, exports six Matplotlib figures as 300 DPI PNG and vector PDF, launches
the existing Streamlit app, captures its actual selected case, validates image
dimensions and numerical results, and creates `outputs/report_figures.zip`.
Figure 7's PDF contains the actual raster screenshot; it is not vector UI artwork.
Chrome or Edge is required for automated capture. The `websockets` browser-protocol
client is already in `requirements-lock.txt`; Playwright is not needed. Set
`REPORT_BROWSER` to a browser executable if automatic discovery fails. A restricted
execution environment may need permission to start Chrome's rendering process.
The capture starts and stops its own local server/browser with a fresh browser
profile under `outputs/logs/report_figures/`, without touching an existing browser.

All outputs are local. Individual case and held-out prediction tables must not be
automatically published to GitHub. The ZIP allowlist includes only the seven
figure pairs, CSV tables, manifest and academic interpretations. It excludes raw
datasets, model binaries, browser profiles, logs, credentials and configuration.

## Outputs and interpretation

`outputs/report_figures/` contains:

| PNG and matching PDF | Content | Inches |
| --- | --- | --- |
| `fig01_position_profiles` | Class counts and ten mean standardized profiles | 6.1 × 4.0 |
| `fig02_variation_pca` | Three per-90 distributions and PCA projection | 6.1 × 4.4 |
| `fig03_confusion_matrices` | Tuned raw LR/RF original holdout counts | 6.1 × 3.3 |
| `fig04_class_metrics_importance` | Per-class F1 and both permutation analyses | 6.1 × 4.4 |
| `fig05_coefficients_similarity` | Fitted LR coefficients and cosine profiles | 6.1 × 4.3 |
| `fig06_player_case` | Training-reference radar and app probabilities | 6.1 × 4.3 |
| `fig07_application` | Real existing application, same player-match | 6.1 × 2.75 |

The complete numerical evidence is under `tables/`. `figure_manifest.json`
records provenance, artifact/input hashes, selected features, preprocessing,
position mapping, model selection, case rule, split checks, capture status and
export validation. `report_figure_findings.md` provides common methodological
notes and a roughly 80–120-word interpretation for each figure. Insert the PNGs
at their native inch sizes in Word and disable Word image compression for export.
Keep the StatsBomb attribution/logo included in the figures.

The historical scores describe **tuned raw** models: LR 76.10% accuracy / 0.6562
macro F1; RF 80.15% / 0.6869. The app-selected **sigmoid RF** instead yields
79.41% / 0.6551 on the same holdout. Figures 3–5 explain the raw experiments;
Figures 6–7 use the previously selected application probability methods.

The source cohort is `outputs/models/week10/observations.parquet`. The entry point
rebuilds eligibility using `week9.load_inputs`, Week 8 per-90 functions and
`modeling.data.build_dataset` over `events_player_match_clean.parquet`, verifies
interval-derived labels, reconstructs the fixed original split and compares
saved predictions by observation ID. It fails on changed source inputs, mismatched
model schemas, altered splits or discrepant saved predictions. Historical score
rounding differences are exported instead of forced to zero.

The ten-profile feature set is the existing `PROFILE_METRICS`. The full cohort is
described using the **saved training-fitted** imputer/scaler. PCA is also fitted
only on the 1,087 training appearances before projecting the full cohort. Its
explained variance percentages are training quantities. One missing completion
percentage is imputed inside model space; missing raw measurements remain missing
in descriptive summaries. All outliers remain in the plots and a separate table
identifies Tukey-fence observations. Per-90 minutes include observed added time.

Cosines use mean standardized ten-feature profiles with the same reference as
Figure 1, preserving negative values. Coefficients are standardized because the
actual fitted LR pipeline includes `StandardScaler`; the twelve largest
maximum-absolute coefficient inputs are displayed for legibility and all thirty
are exported. Permutation error bars are standard deviations across permutations,
not sampling confidence intervals. These holdout diagnostics never change models.

The case is selected deterministically from the original holdout: at least 60
minutes, complete radar inputs, the same highest alternative under both app
predictors, and alternative scores at least 0.25. Maximize the smaller alternative
score, breaking ties by observation ID. This selects **Abdelkarim Hassan Al Haj
Fadlalla, Qatar vs Netherlands, 29 November 2022, match 3857294**, recorded CB,
99.1112 minutes; alternative FB/WB. This is intentionally a strong disagreement,
not a representative case. The radar uses pooled-training empirical midrank
percentiles and class means of those percentile scores. Counts, units and raw
means accompany it. LR score contributions provide supplementary evidence.

## Reproducibility and tests

```powershell
# Complete offline generation, including actual application capture and ZIP.
.venv\Scripts\python.exe scripts/generate_report_figures.py

# Numerical and source-code verification. The local basetemp avoids Windows
# permission problems with a shared system pytest directory.
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp outputs/logs/report-figure-tests
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .

# Optional separate repeat for numerical reproducibility comparison.
.venv\Scripts\python.exe scripts/generate_report_figures.py --output-dir outputs/report_figures_repeat --skip-application
```

`--permutation-repeats N` must be at least 20 (default 30). Omitting the screenshot
or a browser failure is explicitly recorded in the manifest and findings; it
never creates an illustrative replacement. On capture failure the findings give
the exact player, match, model and manual capture instructions. The numerical
workflow and six plots still complete. Full source screenshots are kept in
`outputs/logs/report_figures/` for capture provenance, outside the delivery ZIP.

For a fresh clone, install `requirements-lock.txt` and the editable package as
described in README, acquire/preprocess the actual sources, then run
`scripts/tune_models.py` **only if the original trusted artifacts are absent**.
The report entry point does not retrain missing models or substitute data. A new
environment/source snapshot must be identified separately if it cannot recover
the original configurations, inputs and split. Unit tests use numerical boundary
arrays only; research figures never read test fixtures. Integration checks of
real artifacts/exports skip explicitly in a public clone without local data.

## Repository review and scope decisions

The review covered the source and script inventory, all modeling and application
paths, existing reports/notebooks, configuration, cleaned and derived schemas,
saved model bundles, per-observation predictions and split manifests. Existing
source-separated ingestion, interval reconstruction, cleaning, rate calculations,
feature allowlists, checksum validation, metrics and explanation functions are
reused. Existing Week 8 plots show medians, Week 9 plots show baselines, and Week 10
importance uses only five permutations on training-validation folds; none is a
substitute for the requested report panels and original-holdout importance.

The local cleaned event table has 3,785 appearances (1,995 StatsBomb and 1,790
Wyscout); eligibility retains the 1,359 StatsBomb appearances. Other reviewed
tables include 1,284 event player-season summaries, 143,562 Transfermarkt
appearances, 13,956 Transfermarkt season summaries, 4,729 position intervals,
1,755 source/player/position profiles and 54,581 source-qualified identities.
Wyscout lacks the exact minutes/role labels required for this model; Transfermarkt,
tracking and season aggregates are separate evidence. No tournament-level model
is introduced. Early-stage statements in `docs/LIMITATIONS.md` that no models
exist predate Weeks 9–10; the saved Week 10 implementation and artifacts establish
the scope used here.

Training/test players are disjoint (431/109), but the same 64 matches occur on both
sides. The holdout has been examined previously. Small AM/CM supports, repeated
players, single-tournament coverage, correlated predictors and event-location
proxies restrict interpretation. Classification and class-profile similarity
cannot validate successful positional adaptation.
