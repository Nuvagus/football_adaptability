# Week 10 — Model tuning and interactive positional compatibility prototype

## Completed scope and data

The repository review is recorded in [week_10_repository_review.md](week_10_repository_review.md).
Week 10 extends the existing Week 9 pipeline, retaining the reviewed Week 6
cleaning, Week 8 coverage/per-90 functions, position taxonomy and 30-feature
allowlist. No football observations, labels or performance results were fabricated.

The available model cohort consists of **1,359 eligible player-match observations
from 540 StatsBomb players in 64 men's World Cup 2022 matches**. It contains
CB, FB_WB, DM, CM, AM, WINGER and FORWARD. Eligibility requires at least 30 observed
minutes, at least 80% dominant-position exposure, registered identity, observed
interval labels and attributable events in audited matches. One pass-completion
measurement is missing. Names are joined through exact source/player IDs;
identical names never identify the same player automatically. Missing names use
the source-qualified identifier with an explicit warning.

The existing cleaned inputs also contain Wyscout observations and separate
Transfermarkt tables. Wyscout lacks reliable exact minutes and precise match-role
labels, while Transfermarkt lacks the compatible event matrix and observed
position intervals. Neither is pooled into training. Season profiles, tracking,
360, unavailable PFF/Kaggle inputs and unsupported progressive-pass/duel-win
indicators are not supplied to the classifier.

## Tuning methodology and leakage controls

The Week 9 deterministic first StratifiedGroupKFold holdout is retained:
**1,087 training appearances and 272 test appearances**, with no player shared
between partitions. Five player-grouped training folds select hyperparameters
by macro F1. The same match may contain training and test players; this is not
match-, team-, competition- or time-separated evaluation. This holdout was already
examined in Week 9, so it is not a fresh external confirmation.

`GridSearchCV` evaluates 16 Logistic Regression settings: C in 0.1, 0.3, 1, 3;
class weighting absent/balanced; solver lbfgs/newton-cg. `RandomizedSearchCV`
evaluates 16 reproducibly sampled Random Forest settings spanning 150/300 trees,
unrestricted/8/16 depth, 2/5/10 minimum split samples, 1/2/4 minimum leaf samples,
sqrt/0.5 maximum features, and absent/balanced/balanced_subsample class weighting.
Each search therefore uses 80 validation fits. Searches and forests use one job;
numerical thread pools are bounded during fitting. The seed is 42 throughout.

Preprocessing remains inside every fitted Pipeline. Training medians impute
missing cells; columns entirely absent in a fitting fold are dropped there.
Logistic Regression additionally applies a training-fitted StandardScaler.
Identifiers, names, labels, minutes, teams, eligibility flags and position history
never enter the predictors. Test values do not fit transformations or select
parameters. The fitted models remain trained on the training partition; the app
does not refit them on the holdout.

Selected settings:

| Algorithm | Selected hyperparameters | Mean training CV macro F1 |
| --- | --- | ---: |
| Logistic Regression | C=0.3, balanced weights, lbfgs; max_iter=2000 | 0.6686 |
| Random Forest | 150 trees, unrestricted depth, split=2, leaf=1, max_features=0.5, balanced weights | 0.6943 |

Search candidates and fold scores are exported under
[`outputs/reports/week10`](../outputs/reports/week10/). Configuration records input
and source-code SHA-256 hashes, exact packages, feature/class order and timing.
The verification checks reproduce the original Week 9 baseline scores.

## Probability reliability

Raw and sigmoid-calibrated candidates are compared using out-of-fold predictions
within the training partition. Each of five outer training folds excludes its
validation players; sigmoid calibration inside the fitting subset uses three
additional player-grouped folds. Final calibration also uses three player-grouped
folds, with `ensemble=False` preserving a single full-training base Pipeline.
Raw versus sigmoid selection minimizes pooled training OOF log loss, preferring
raw in a tie. No test metric enters this decision. Isotonic calibration is omitted
because the minority samples are small.

The hyperparameters were selected using the same training cohort, so these
probability-selection diagnostics are **not fully nested, independent estimates**
of the complete selection process. Only the retained holdout is used for the
reported final performance comparison, subject to its Week 9 reuse limitation.

| Algorithm | Raw OOF log loss | Sigmoid OOF log loss | App choice |
| --- | ---: | ---: | --- |
| Logistic Regression | 0.7118 | 0.8448 | Raw |
| Random Forest | 0.6594 | 0.6468 | Sigmoid |

Log loss, multiclass Brier score (sum across classes, range 0–2), eight-bin top-label
expected calibration error (ECE), and top-label/classwise reliability diagrams
are exported. Empty bins are omitted and occupied-bin counts are visible.
Reliability estimates have sampling uncertainty; ECE depends on binning. These
diagnostics evaluate observed-position probabilities, not adaptation outcomes.

## Actual held-out evaluation

All rows below use the same 272 appearances. Values are rounded from
[`test_metrics.csv`](../outputs/reports/week10/test_metrics.csv).

| Model | Variant | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Week 9 baseline | 0.7500 | 0.6707 | 0.6696 | 0.6707 | 0.6512 |
| Logistic Regression | Tuned raw **(app)** | 0.7610 | 0.6735 | 0.6729 | 0.6735 | 0.6562 |
| Logistic Regression | Tuned sigmoid | 0.7500 | 0.5952 | 0.5331 | 0.5952 | 0.5583 |
| Random Forest | Week 9 baseline | 0.7904 | 0.6393 | 0.6521 | 0.6393 | 0.6227 |
| Random Forest | Tuned raw | 0.8015 | 0.6912 | 0.6879 | 0.6912 | 0.6869 |
| Random Forest | Tuned sigmoid **(app)** | 0.7941 | 0.6621 | 0.6533 | 0.6621 | 0.6551 |

| Model / variant | Log loss | Multiclass Brier | Top-label ECE |
| --- | ---: | ---: | ---: |
| Logistic Regression baseline | 0.7107 | 0.3633 | 0.0579 |
| Logistic Regression tuned raw | 0.7014 | 0.3609 | 0.0456 |
| Logistic Regression tuned sigmoid | 0.8096 | 0.4088 | 0.1977 |
| Random Forest baseline | 0.6552 | 0.3116 | 0.1509 |
| Random Forest tuned raw | 0.5790 | 0.2919 | 0.0916 |
| Random Forest tuned sigmoid | 0.5956 | 0.2852 | 0.0673 |

Tuning improved the measured raw macro F1 by 0.0050 for Logistic Regression and
0.0642 for Random Forest. These single-split differences have no significance
claim. Forest calibration improved measured Brier/ECE but worsened held-out log
loss and macro F1 relative to the raw tuned forest. The training-selected choice
is retained and the tradeoff shown, rather than selecting again on test results.

![Actual held-out model comparison](../outputs/figures/week10/model_comparison.png)

Per-class precision, recall, F1 and support, six confusion matrices, class counts
and fitted feature statistics accompany these aggregates. Small AM/CM samples
remain important: the test set contains only 11 AM and 18 CM observations. Macro
F1 gives rare positions the same weight as common positions, exposing weaknesses
that overall accuracy can obscure.

## Application architecture and implemented features

Run `streamlit run app.py` from an installed project environment. The entry point
delegates to `dashboard/app.py`. `dashboard/data.py` validates artifacts, player
identities and inference inputs; `dashboard/explanations.py` computes numerical
evidence. `modeling/tuning.py` and `modeling/probability.py` support the offline
`scripts/tune_models.py` workflow. Existing Week 9 functionality is reused.

The light-themed dashboard provides Player Explorer, Model Performance and About
navigation. It includes searchable real names, exact match selection, verified
recorded role/source, eligible match counts/minutes, coverage warnings, ranked
position probabilities, top three alternatives, and both model choices. The
default filter shows held-out players. Training-player predictions are explicitly
labeled. Total minutes cover eligible recorded appearances, not a season/career.

The explanation panel contains selectable position references, observed values,
mean/median/standard deviation, quartiles, differences and percentile bars.
Logistic Regression adds favorable/unfavorable model contributions relative to
a selectable competitor. Optional two-player comparison uses independently
selected eligible matches and the same provider, feature definitions and model.
Performance displays actual baseline/tuned metrics, per-class results, confusion
matrices, calibration diagnostics, global features and class distribution.

Models and validated observations are cached; player selection performs inference
without training. A manifest validates checksums, package versions, feature order,
classes and input integrity before model loading. Missing or incompatible files
produce actionable startup instructions. Joblib is trusted-local-only executable
serialization, not an upload format. No database, authentication, API service or
separate frontend was introduced. The cached provider logo supports offline attribution.

## Explanation methodology

Reference profiles use **training appearances only**, with observed feature values
and no descriptive imputation. Each position/feature has mean, median, sample
standard deviation, 10th/25th/75th/90th percentiles and valid appearance/player
counts. The player's own training appearances are all excluded from their live
comparison. Fewer than 20 players or 30 valid appearances triggers a small-sample
warning; these are display caution thresholds, not validated inferential rules.
The distributions weight appearances equally; repeated appearances are not
independent player samples. Percentiles use midranks for ties, and higher does not
necessarily mean better. Deterministic sentences print computed values,
directions and reference sample sizes, without invented football judgments.

For multinomial Logistic Regression, let z be the fitted transformed input,
beta the coefficients and b the intercept. For selected class a and competitor c:

`score_a - score_c = (b_a - b_c) + sum_j z_j * (beta_aj - beta_cj)`.

The sum equals the raw log probability ratio. Each feature therefore contributes
according to both its transformed value and coefficient difference. Positive and
negative contributions support opposing classes relative to that competitor.
Missing inputs using training-median imputation are flagged. The plot shows the
12 largest magnitudes; the full table and intercept reconciliation include all
features. This is a model explanation, not causal evidence. For a calibrated
wrapper it would still explain the underlying raw score, not the nonlinear
calibrated probability. The actual app Logistic Regression choice is raw.

Random Forest global permutation importance measures the macro F1 drop after
shuffling each feature in held-out training-validation folds, five repeats per
fold. Error bars summarize fold/repeat variation, not confidence intervals.
Correlated features can conceal or distribute importance. No global importance
is presented as a local explanation: individual forest views explicitly label
their evidence as descriptive. SHAP was not required for the working prototype.

## Validation and reproducibility

The original 99-test baseline passed before implementation. The new technical
fixture tests cover exact identities and namesakes, name fallback, missing and
invalid profiles, feature schemas, preprocessing, probabilities/rankings,
training-only references, self-exclusion, numerical explanation text, binary and
multiclass contribution reconstruction, artifact corruption/schema rejection,
the offline workflow, and interactive navigation/model/player/match switching.
Synthetic fixtures exist only inside temporary test directories.

Final verification passed: **128 tests**, Ruff lint and formatting, saved-model
prediction/metric checks, all six real-data UI checks, and HTTP health/HTML startup.
The isolated repeat matched **32 artifact/result comparisons**, including
byte-identical fitted models, observations, references and row-level predictions.
Input and source-code hashes matched; Week 9 baseline results were reproduced.
The seven pre-existing modified generic reports were checked and left unchanged.

`python scripts/verify_week10.py --reproduce` records the full-suite outcome,
lint/format status, saved-artifact predictions/metrics, original baseline
agreement, input/code hashes, real-data UI checks, local HTTP startup and an
isolated reproducibility comparison. The authoritative execution record is
[`execution_checks.json`](../outputs/reports/week10/execution_checks.json).
The scientific figure is regenerated with `python scripts/plot_week10.py`.
Browser screenshot/layout inspection was unavailable; Streamlit interaction
tests and HTTP startup checks are the application verification methods used.

## Scientific limitations and future work

This classifier recognizes the dominant position **already played in the same
match**. Performance is affected by that role, team tactics, opponents and match
context; it is neither a prematch forecast nor evidence of successful conversion.
Events omit much off-ball information. Coordinate distances are normalized pitch
units, not metres. Eligibility and match-level rates can introduce selection and
small-exposure variability. The taxonomy combines full-backs/wing-backs and
wingers/wide midfielders; goalkeepers and unknown labels are excluded.

Sixty-six players have more than one eligible observed match role; 28 held-out
appearances belong to such players. An exploratory classification table is saved,
but this has no future-success outcome or counterfactual comparison and does not
validate adaptability. No claim of calibration or generalization across leagues,
seasons, providers or tactical environments is established.

Future research should expand verified competitions, use temporal and team-aware
validation, quantify uncertainty with player-aware resampling, and define outcomes
after real position changes. Optional advanced local tree attribution and public
deployment remain deferred. Code, aggregate reports and the presentation figure
are versioned; provider observations and fitted binaries remain local under the
repository's existing data-publication policy.

Implementation references: [scikit-learn calibration](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).
