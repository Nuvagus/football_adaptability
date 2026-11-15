"""Aggregate plots and an evidence-based report for the initial classifiers."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET
from positional_adaptability.modeling.evaluation import METRICS
from positional_adaptability.reporting import table


def class_distribution(cohort, train, test, classes):
    rows = []
    for split, part in [("all", cohort), ("train", train), ("test", test)]:
        for label in classes:
            group = part[part[TARGET].eq(label)]
            rows.append(
                {
                    "partition": split,
                    "class": label,
                    "observations": len(group),
                    "unique_players": group[GROUP].nunique(),
                }
            )
    return pd.DataFrame(rows)


def plot_results(result, distribution, effects, classes, destination):
    destination.mkdir(parents=True, exist_ok=True)
    files = []

    def save(fig, name):
        fig.text(
            0.01,
            0.01,
            "Data: StatsBomb World Cup 2022 | Week 9 observed-position classification",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        fig.savefig(destination / name, dpi=160)
        plt.close(fig)
        files.append(name)

    labels = {
        "dummy": "Dummy",
        "logistic_regression": "Logistic regression",
        "random_forest": "Random forest",
    }
    colors = ["#8c939b", "#167c80", "#d57a35"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, partition in zip(axes, ["test", "cv"]):
        for index, (name, color) in enumerate(zip(labels, colors)):
            if partition == "test":
                values = result["metrics"].set_index("model").loc[name, METRICS].astype(float)
                errors = None
            else:
                rows = result["cv"][result["cv"].model.eq(name)][METRICS]
                values, errors = rows.mean(), rows.std(ddof=1)
            ax.bar(
                np.arange(len(METRICS)) + (index - 1) * 0.25,
                values,
                width=0.25,
                color=color,
                label=labels[name],
                yerr=errors,
                capsize=2,
            )
        ax.set_xticks(range(len(METRICS)), [m.replace("_", "\n") for m in METRICS])
        ax.set_ylim(0, 1)
        ax.set_title(
            "Held-out players" if partition == "test" else "Training-only grouped CV (mean ± SD)"
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    save(fig, "model_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, matrix) in zip(axes, result["confusion"].items()):
        # Color is within-true-class recall; annotations retain actual row counts.
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if rates[i, j] > 0.55 else "black",
                )
        ax.set_xticks(range(len(classes)), classes, rotation=50, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Observed class")
        ax.set_title(labels[name])
    fig.suptitle(
        "Test confusion matrices: cell counts; blue intensity = fraction of observed class"
    )
    save(fig, "confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, column in zip(axes, ["observations", "unique_players"]):
        for index, split in enumerate(["train", "test"]):
            values = (
                distribution[distribution.partition.eq(split)]
                .set_index("class")
                .loc[classes, column]
            )
            ax.bar(
                np.arange(len(classes)) + (index - 0.5) * 0.38,
                values,
                width=0.38,
                label=split,
                color=["#167c80", "#d57a35"][index],
            )
        ax.set_xticks(range(len(classes)), classes, rotation=25)
        ax.set_ylabel(column.replace("_", " "))
        ax.legend()
        ax.set_title(
            "Player-match observations"
            if column == "observations"
            else "Distinct players per class (not additive)"
        )
    save(fig, "class_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, name in zip(axes, ["logistic_regression", "random_forest"]):
        subset = effects[effects.model.eq(name)].copy()
        subset["absolute_value"] = subset.value.abs()
        importance = subset.groupby("feature").absolute_value.mean().nlargest(12).sort_values()
        ax.barh(
            importance.index,
            importance,
            color="#167c80" if name == "logistic_regression" else "#d57a35",
        )
        ax.set_title(labels[name])
        ax.set_xlabel(
            "Mean |standardized coefficient| across classes"
            if name == "logistic_regression"
            else "Training mean decrease in impurity"
        )
    fig.suptitle(
        "Initial feature analysis: association with observed role, not causal adaptability"
    )
    save(fig, "feature_analysis.png")
    return files


def write_report(path, quality, split, result, distribution, effects, cfg, figures):
    performance = [
        [r.model] + [f"{getattr(r, m):.4f}" for m in METRICS]
        for r in result["metrics"].itertuples()
    ]
    cv_rows = []
    for name, rows in result["cv"].groupby("model", sort=False):
        cv_rows.append(
            [name] + [f"{rows[m].mean():.4f} ± {rows[m].std(ddof=1):.4f}" for m in METRICS]
        )
    class_rows = []
    for label in quality["class_rows"]:
        counts = distribution[distribution["class"].eq(label)].set_index("partition")
        class_rows.append(
            [
                label,
                quality["class_rows"][label],
                quality["class_players_nonadditive"][label],
                int(counts.loc["train", "observations"]),
                int(counts.loc["test", "observations"]),
            ]
        )
    per_class = [
        [r.model, r._1, f"{r.precision:.4f}", f"{r.recall:.4f}", f"{r.f1:.4f}", r.support]
        for r in result["per_class"].itertuples()
    ]
    forest = effects[effects.model.eq("random_forest")].nlargest(5, "value")
    best_cv = result["cv"].groupby("model").macro_f1.mean().idxmax()
    best_test = result["metrics"].set_index("model").macro_f1.idxmax()
    weakest = []
    for name, rows in result["per_class"].groupby("model", sort=False):
        if name != "dummy":
            row = rows.loc[rows.recall.idxmin()]
            weakest.append(
                f"- {name}: lowest test recall is {row['class']} at {row.recall:.4f} "
                f"({int(row.support)} test observations)."
            )
    report = f"""# Week 9 — Machine learning development and initial evaluation

## Available data and repository review

This report is generated by `python scripts/train_models.py` from the existing local
cleaned snapshot. See [the repository review](../../../docs/week_09_repository_review.md).
Week 6 cleaning, Week 8 event-coverage guards, per-90 calculations and the existing
position taxonomy are reused. No new football observations or alternate positions
are generated. `dataset_inventory.csv` lists every local processed Parquet table.
`configuration.json` records exact inputs/code hashes, settings and dependency versions.

The input contains {quality["input_rows"]:,} event appearances: {quality["input_rows_by_source"]}.
Distinct source-qualified players: {quality["input_players_by_source"]}.
The eligible cohort contains **{quality["eligible_rows"]:,} observations from
{quality["eligible_players"]:,} StatsBomb players**, from the men's World Cup 2022.
There are {quality["excluded_rows"]:,} excluded appearances. Rule failure counts overlap
and are saved in `data_quality.json`; local `eligibility_audit.csv` identifies every row.
Separate Transfermarkt cleaned tables contain reported goals/assists and minutes,
but lack observed interval labels. Wyscout lacks reliable exact minutes and fine-grained
match roles. Neither provider is pooled into training. Tracking/360 samples and
unavailable PFF/Kaggle inputs supply no predictors. Season aggregates and Week 8
cohort-wide standardized values are not used.

Eligibility requires registered identity, a known outfield label observed in match
intervals, the existing minimum exposure/share rules, audited event coverage and
attributable player events. Eligible labels, dominant shares and minutes are checked
against the original position intervals. {quality["exact_duplicates_removed"]} identical copies were removed;
conflicting keys, missing provenance and generated/unverified observations fail validation.

## Problem, classes and selected features

The target is the **observed dominant position in the same match**, not success after
a position change and not a prematch forecast. All seven observed outfield classes
are retained: the smallest has {min(quality["class_players_nonadditive"].values())} distinct players,
above the configured minimum {cfg["minimum_class_players"]}. Every holdout/CV partition
contains every class. No new merging is justified for this initial experiment;
GK/UNKNOWN remain excluded. Existing FB/WB and winger/wide-midfielder groupings are
inherited research simplifications. Small AM/CM samples remain a serious limitation.

{table(["Class", "All rows", "Distinct players within class", "Train rows", "Test rows"], class_rows)}

Per-class player counts overlap because players can contribute different observed roles.
The largest/smallest observation ratio is {quality["majority_minority_row_ratio"]:.2f}.
The fixed {len(FEATURES)}-feature allowlist is:

{", ".join("`" + f + "`" for f in FEATURES)}.

These describe passing, shooting, carrying/dribbling, defensive actions, recovery,
chance creation and recorded-event location. Directional/zone passing and event
locations are spatial indicators; pressure and defensive action rates are limited
tactical proxies, not full tactical or off-ball measurements. Distances use normalized
coordinates, not metres. Tackles/recoveries do not necessarily mean successful actions.
`feature_inventory.csv` records every input column, units, selection reasons and
split-specific missingness. Legacy aerial losses, duplicate defensive-duel counts,
incomplete located-event totals, IDs/names, teams, labels, eligibility/share fields,
minutes, position history and external metadata are excluded.

Missing selected-feature cells: {quality["missing_cells"]}; affected eligible
observations: {quality["rows_with_missing_features"]}. Missing values remain null
in exported research data. Only model inputs receive training-median imputation;
columns entirely missing in a fitting partition are dropped there. No outlier removal
or clipping uses Week 8's whole-cohort descriptive fences. Feature choices were fixed
before the test evaluation; test missingness is an audit, not a selection rule.

## Methodology and leakage control

Seed {cfg["random_state"]} and sorted source/match/player keys make the split reproducible.
The first of {cfg["holdout_folds"]} shuffled StratifiedGroupKFold folds is fixed as the
holdout; no fold or seed is selected using model scores. There are
**{split["train_rows"]} training rows ({split["train_players"]} players)** and
**{split["test_rows"]} test rows ({split["test_players"]} players)**, with
{split["player_overlap"]} shared players. The test row fraction is {split["test_fraction_rows"]:.2%}.
Player grouping also applies to {split["cv_folds"]}-fold cross-validation entirely within
the training partition, including players observed in multiple classes. Class coverage
is checked in every fold. Row-level split/fold manifests stay local for reproducibility.

DummyClassifier always predicts the most frequent training class. Logistic regression
uses median imputation, StandardScaler, L2 regularization and
`{cfg["logistic_regression"]}`. Random forest uses median imputation and
`{cfg["random_forest"]}`. Class weighting is fitted from each training subset.
There is no hyperparameter search, resampling or synthetic oversampling. Every CV fit
clones the complete preprocessing/model Pipeline. Final saved models are fitted on
the training partition only; the holdout is never added to the fit.

The implementation follows scikit-learn's
[pipeline leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html)
and [group-stratified splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
Stratification is approximate under whole-player grouping. All {split["shared_matches"]}
matches are shared across train/test: this experiment measures unseen players in the
same tournament, not unseen matches, teams, competitions or future time periods.

## Initial held-out results

All models use exactly the same test observations. Undefined precision/F1 is set
to zero, including classes never predicted by the dummy baseline.

{table(["Model"] + METRICS, performance)}

Macro F1 and balanced accuracy receive priority because ordinary accuracy can reward
majority-class predictions. Macro metrics weight each class equally; balanced accuracy
equals macro recall here because every class has test support. Per-class support and
confusions must accompany averages, particularly for small classes.

{table(["Model", "Class", "Precision", "Recall", "F1", "Test support"], per_class)}

{chr(10).join(weakest)}

These class failures limit any recommendation based on the overall accuracy.

Training-only grouped CV, unweighted mean ± sample SD across folds:

{table(["Model"] + METRICS, cv_rows)}

`{best_cv}` has the largest mean CV macro F1; `{best_test}` has the largest test
macro F1 in this fixed run. These are point comparisons, not statistical superiority
claims. Fold SD is descriptive variability, not a confidence interval; folds share
training observations. No training-set score is presented as test performance.
`cv_metrics.csv` retains all fold scores and validation sizes.

## Feature analysis and figures

Random-forest impurity importance ranks these training predictors highest:
{", ".join(f"{r.feature} ({r.value:.4f})" for r in forest.itertuples())}.
The signed logistic coefficients for every class are exported in `feature_effects.csv`;
the plot summarizes mean absolute coefficients per training-standardized feature.
Correlated rates can redistribute coefficient magnitude and tree importance.
Impurity importance can favor continuous/high-cardinality predictors and is not
independent test importance. Neither analysis establishes causation or adaptability.

"""
    for name in figures:
        report += f"![{name.replace('_', ' ')}](../../figures/week9/{name})\n\n"
    report += """## Interpretation and limitations

Predicted probabilities describe relative resemblance to observed class patterns in
this selected dataset. They are uncalibrated, affected by class weighting, restricted
to the seven known classes and forced to sum to one. They are **not probabilities of
successful positional adaptation**, evidence of an alternative position played, or
independent suitability ratings. No calibrated compatibility threshold is justified.
Predictions/probabilities are exported locally for research inspection only.

Repeated appearances overweight frequently selected players; team style, opponents
and shared matches remain dependencies. The same-match performance reflects the
role already assigned, and spatial features may strongly encode that assignment.
Whole-match rates can include exposure outside the dominant role up to the configured
non-dominant share limit (20% under the default 80% dominance rule).
Short appearances, rare actions and small classes make estimates noisy. Event
coverage confirms the supplied sample, not complete real-world performance. This
single men's international tournament cannot establish broader transferability.
There is no independent success/adaptation outcome or causal analysis.

## Reproduction, artifacts and Week 10

Install `requirements-lock.txt`, then `pip install -e . --no-deps`; run
`python scripts/train_models.py`. The command validates existing cleaned inputs and
reuses Week 8 coverage/rate functions without downloading or rewriting upstream data.
It exports three local fitted Pipelines under `outputs/models/week9/`; model files
can retain training measurements and are excluded from Git with provider records.
Only load trusted model files, using the recorded dependency versions.
`model_artifacts.json` records sizes and hashes. Aggregate metrics, figures, configuration
and this report are versioned. Local features, exclusions, fold manifests and test
probabilities live under `data/processed/research/week9/`.
`execution_checks.json` separately records checks actually executed.

Week 10 priorities:

1. Tune logistic C/class weighting and forest leaf size/depth/max_features using
   training-only grouped CV and macro F1; preserve this holdout and avoid test-driven tuning.
2. Compare event-only and spatial-inclusive features, reduce redundant passing rates,
   and inspect validation-fold permutation importance and AM/CM confusions.
3. Examine grouped resampling uncertainty, stricter exposure thresholds and
   player-balanced scoring; report how each changes coverage and class support.
4. Validate on new matches/teams/seasons or an external competition; shared tournament
   context remains unresolved by player grouping alone.
5. Evaluate probability calibration on grouped training validation, and define an
   independent adaptation-success outcome before interpreting probabilities as suitability.

Data source: **StatsBomb**. Source-specific definitions and terms are documented in
[DATA_SOURCES.md](../../../docs/DATA_SOURCES.md).

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)
"""
    path.write_text(report, encoding="utf-8")
