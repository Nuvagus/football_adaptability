"""Publication-sized report panels, numerical evidence, manifest and delivery ZIP."""

import argparse
import importlib.metadata
import platform
import textwrap
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from positional_adaptability.core import ROOT, sha256, write_json  # noqa: E402
from positional_adaptability.dashboard.data import MODEL_NAMES, POSITION_NAMES  # noqa: E402
from positional_adaptability.features.per90_features import (  # noqa: E402
    METRIC_LABELS,
    POSITION_LABELS,
    PROFILE_METRICS,
)
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET  # noqa: E402
from positional_adaptability.visualization.report_data import (  # noqa: E402
    BOX_FEATURES,
    CASE_RULE,
    POSITION_ORDER,
    RADAR_FEATURES,
    SEED,
    build_case,
    describe_cohort,
    evaluate_saved_models,
    export_tables,
    load_verified_experiment,
)

POSITION_COLORS = dict(
    zip(
        POSITION_ORDER,
        ["#4477AA", "#66AABB", "#228833", "#CCBB44", "#AA3377", "#EE7733", "#8855AA"],
    )
)
MODEL_COLORS = {"logistic_regression": "#35659B", "random_forest": "#C06326"}
SHORT = [POSITION_LABELS[p] for p in POSITION_ORDER]
FEATURE_LABELS = {f: f.replace("_per90", "").replace("_", " ").capitalize() for f in FEATURES}
FEATURE_LABELS.update(METRIC_LABELS)
FEATURE_LABELS.update(
    {
        "average_x": "Mean event x",
        "average_y": "Mean event y",
        "x_std": "Event x spread",
        "y_std": "Event y spread",
        "pass_completion_pct": "Pass completion (%)",
        "xg_per90": "Expected goals",
        "carry_distance_per90": "Carry distance",
        "passes_into_final_third_per90": "Passes to final third",
        "passes_into_penalty_area_per90": "Passes to penalty area",
    }
)
SPECS = {
    "fig01_position_profiles": (6.1, 4.0),
    "fig02_variation_pca": (6.1, 4.4),
    "fig03_confusion_matrices": (6.1, 3.3),
    "fig04_class_metrics_importance": (6.1, 4.4),
    "fig05_coefficients_similarity": (6.1, 4.3),
    "fig06_player_case": (6.1, 4.3),
    "fig07_application": (6.1, 2.75),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#616975",
    "text.color": "#202630",
    "axes.labelcolor": "#202630",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def title(ax, text):
    ax.set_title(text, loc="left", pad=7, fontweight="bold")


def footer(fig, text):
    fig.text(
        0.02, 0.022, textwrap.fill(text, width=106), fontsize=6.2, va="bottom", color="#4a5058"
    )
    logo = ROOT / "assets/statsbomb-logo.png"
    if logo.exists():
        ax = fig.add_axes([0.87, 0.015, 0.115, 0.045])
        ax.imshow(plt.imread(logo))
        ax.axis("off")


def save_figure(fig, directory, name, checks):
    """Preserve the exact requested page dimensions, including labels and legends."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    inside = (
        box.x0 >= -0.015
        and box.y0 >= -0.015
        and box.x1 <= width + 0.015
        and box.y1 <= height + 0.015
    )
    checks[name] = {
        "dimensions_inches": [float(width), float(height)],
        "all_artist_bounds_inside_canvas": bool(inside),
        "artist_bounds_inches": [float(v) for v in box.extents],
    }
    if not inside:
        raise ValueError(f"Figure content extends beyond canvas: {name}: {box.extents}")
    fig.savefig(directory / f"{name}.png", dpi=300)
    fig.savefig(
        directory / f"{name}.pdf",
        metadata={
            "Creator": "Football positional adaptability report workflow",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def plot_profiles(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig01_position_profiles"])
    ax = fig.add_axes([0.11, 0.68, 0.84, 0.24])
    counts = d["counts"].observations
    bars = ax.bar(SHORT, counts, color=list(POSITION_COLORS.values()), width=0.64)
    ax.bar_label(bars, padding=2, fontsize=7)
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Appearances")
    title(ax, f"(a) Recorded positions (n = {len(d['observations']):,})")
    ax = fig.add_axes([0.11, 0.26, 0.76, 0.32])
    values = d["profiles"].to_numpy()
    limit = max(abs(values.min()), abs(values.max()))
    im = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_yticks(range(7), SHORT)
    ax.set_xticks(
        range(len(PROFILE_METRICS)),
        [FEATURE_LABELS[f] for f in PROFILE_METRICS],
        rotation=36,
        ha="right",
        rotation_mode="anchor",
    )
    title(ax, "(b) Mean standardized performance profiles")
    for (i, j), value in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if abs(value) > limit * 0.62 else "#202630",
        )
    colorbar = fig.colorbar(im, cax=fig.add_axes([0.90, 0.26, 0.018, 0.32]))
    colorbar.set_label("Mean z-score", fontsize=7, labelpad=3)
    footer(
        fig,
        "StatsBomb · All indicators are per 90 min; z-scores use training mean and SD (n = 1,087).",
    )
    save_figure(fig, out, "fig01_position_profiles", checks)


def plot_variation(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig02_variation_pca"])
    for i, feature in enumerate(BOX_FEATURES):
        ax = fig.add_axes([0.09 + i * 0.317, 0.64, 0.265, 0.25])
        groups = [
            d["observations"].loc[d["observations"][TARGET].eq(p), feature].dropna()
            for p in POSITION_ORDER
        ]
        boxes = ax.boxplot(
            groups,
            patch_artist=True,
            widths=0.62,
            medianprops={"color": "#202630", "linewidth": 1},
            flierprops={"markersize": 1.7, "markeredgewidth": 0.4, "alpha": 0.6},
            whiskerprops={"linewidth": 0.6},
            capprops={"linewidth": 0.6},
        )
        for box, color in zip(boxes["boxes"], POSITION_COLORS.values()):
            box.set(facecolor=color, alpha=0.7, linewidth=0.6)
        ax.set_xticks(range(1, 8), SHORT, rotation=45, ha="right", fontsize=6.7)
        if i == 0:
            ax.set_ylabel("Count / 90 min", labelpad=1)
        title(ax, ("(a) " if i == 0 else "") + FEATURE_LABELS[feature])
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax = fig.add_axes([0.09, 0.14, 0.88, 0.36])
    scores = d["pca_scores"]
    for position in POSITION_ORDER:
        part = scores[scores.position.eq(position)]
        ax.scatter(
            part.PC1,
            part.PC2,
            s=8,
            alpha=0.44,
            c=POSITION_COLORS[position],
            linewidths=0,
            label=POSITION_LABELS[position],
            rasterized=False,
        )
    variance = d["pca_variance"].explained_variance_ratio
    ax.set_xlabel(f"PC1 ({variance.iloc[0]:.1%} of training variance)", labelpad=2)
    ax.set_ylabel(f"PC2 ({variance.iloc[1]:.1%})")
    title(ax, "(b) PCA projection of all eligible appearances")
    ax.legend(
        ncols=7,
        loc="upper right",
        frameon=False,
        columnspacing=0.85,
        handletextpad=0.2,
        markerscale=1.6,
    )
    ax.grid(alpha=0.15, linewidth=0.5)
    footer(
        fig,
        "StatsBomb · n = 1,359; no outliers removed. Scaling and PCA fitted on 1,087 training rows.",
    )
    save_figure(fig, out, "fig02_variation_pca", checks)


def plot_confusion(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig03_confusion_matrices"])
    for k, (name, counts) in enumerate(d["confusion"].items()):
        ax = fig.add_axes([0.10 + k * 0.445, 0.24, 0.35, 0.60])
        percentages = counts / counts.sum(axis=1, keepdims=True) * 100
        im = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(7), SHORT, rotation=40, ha="right")
        ax.set_yticks(range(7), SHORT)
        ax.set_xlabel("Predicted position", labelpad=3)
        ax.set_ylabel("Actual position" if k == 0 else "", labelpad=2)
        title(ax, f"({chr(97 + k)}) {MODEL_NAMES[name]}")
        for (i, j), value in np.ndenumerate(counts):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if percentages[i, j] > 55 else "#202630",
            )
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.24, 0.018, 0.60]))
    cb.ax.set_title("Row %", fontsize=7, pad=6)
    footer(
        fig,
        "StatsBomb · Original holdout: n = 272. Tuned raw models; cell labels are absolute counts.",
    )
    save_figure(fig, out, "fig03_confusion_matrices", checks)


def plot_metrics(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig04_class_metrics_importance"])
    ax = fig.add_axes([0.09, 0.65, 0.88, 0.25])
    x = np.arange(7)
    for i, name in enumerate(MODEL_NAMES):
        subset = (
            d["classification"].query("model == @name").set_index("position").loc[POSITION_ORDER]
        )
        ax.bar(
            x + (i - 0.5) * 0.36,
            subset.f1_score,
            0.36,
            color=MODEL_COLORS[name],
            label=MODEL_NAMES[name],
        )
    ax.set_xticks(
        x,
        [
            f"{s}\n(n={int(d['counts'].loc[p, 'test_observations'])})"
            for p, s in zip(POSITION_ORDER, SHORT)
        ],
    )
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    title(ax, "(a) Per-position holdout performance")
    ax.legend(loc="upper right", bbox_to_anchor=(1.01, 1.36), ncols=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    shown_importance = (
        d["importance"].sort_values("mean", ascending=False, kind="stable").groupby("model").head(8)
    )
    importance_limits = (
        min(0, float((shown_importance["mean"] - shown_importance["std"]).min())),
        float((shown_importance["mean"] + shown_importance["std"]).max()) * 1.08,
    )
    for i, name in enumerate(MODEL_NAMES):
        ax = fig.add_axes([0.235 + i * 0.49, 0.14, 0.24, 0.32])
        importance = (
            d["importance"]
            .query("model == @name")
            .sort_values("mean", ascending=False, kind="stable")
            .head(8)
            .iloc[::-1]
        )
        ax.barh(
            range(8),
            importance["mean"],
            xerr=importance["std"],
            color=MODEL_COLORS[name],
            height=0.62,
            error_kw={"elinewidth": 0.8, "capsize": 2},
        )
        ax.set_yticks(range(8), [FEATURE_LABELS[f] for f in importance.feature], fontsize=6.7)
        ax.axvline(0, color="#444444", linewidth=0.6)
        ax.set_xlim(*importance_limits)
        ax.set_xlabel("Decrease in macro F1", labelpad=3, fontsize=7)
        ax.locator_params(axis="x", nbins=3)
        ax.set_title(f"({chr(98 + i)}) {MODEL_NAMES[name]}", loc="right", pad=9, fontsize=8.5)
    repeats = d["importance"].repeats.iloc[0]
    footer(
        fig,
        f"StatsBomb · n = 272; tuned raw pipelines. Importance: mean ± SD, {repeats} permutations, seed 42.",
    )
    save_figure(fig, out, "fig04_class_metrics_importance", checks)


def plot_coefficients(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig05_coefficients_similarity"])
    ax = fig.add_axes([0.25, 0.23, 0.275, 0.65])
    values = d["coefficients"][d["coefficient_features"]].T.to_numpy()
    limit = abs(values).max()
    im = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(7), SHORT, rotation=45, ha="right")
    ax.set_yticks(range(12), [FEATURE_LABELS[f] for f in d["coefficient_features"]], fontsize=7)
    title(ax, "(a) Logistic coefficients")
    cb = fig.colorbar(im, cax=fig.add_axes([0.25, 0.125, 0.275, 0.018]), orientation="horizontal")
    cb.set_label("Coefficient per training SD", fontsize=7, labelpad=2)
    ax = fig.add_axes([0.65, 0.40, 0.31, 0.44])
    values = d["similarity"].to_numpy()
    im = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(7), SHORT, rotation=45, ha="right")
    ax.set_yticks(range(7), SHORT)
    title(ax, "(b) Profile similarity")
    for (i, j), value in np.ndenumerate(values):
        label = f"{value:.2f}".replace("0.", ".").replace("-", "−")
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            fontsize=6.1,
            color="white" if abs(value) > 0.65 else "#202630",
        )
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.65, 0.29, 0.31, 0.018]), orientation="horizontal", ticks=[-1, 0, 1]
    )
    cb.set_label("Cosine similarity", fontsize=7, labelpad=2)
    fig.text(
        0.65,
        0.20,
        "10 shared performance indicators\nFull-cohort mean z-profiles\nNegative values retained",
        fontsize=7,
        linespacing=1.3,
        va="top",
    )
    footer(
        fig,
        "StatsBomb · (a) 12 largest |coefficients| of 30 fitted inputs. (b) n = 1,359; training-based scale.",
    )
    save_figure(fig, out, "fig05_coefficients_similarity", checks)


def plot_case(d, out, checks):
    fig = plt.figure(figsize=SPECS["fig06_player_case"])
    player, alternative = d["case"], d["alternative"]
    fig.text(0.04, 0.96, player.display_name, fontsize=10, fontweight="bold", va="top")
    fig.text(
        0.04,
        0.90,
        f"{str(player.match_date)[:10]} · {player.team} vs {player.opponent} · {player.minutes_played:.1f} min\nRecorded: {POSITION_NAMES[player[TARGET]]} ({POSITION_LABELS[player[TARGET]]}) · Alternative: {POSITION_LABELS[alternative]}",
        fontsize=8,
        va="top",
        linespacing=1.5,
    )
    ax = fig.add_axes([0.10, 0.28, 0.34, 0.40], projection="polar")
    angles = np.arange(6) * 2 * np.pi / 6
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"], fontsize=5.8, color="#555555")
    ax.set_rlabel_position(18)
    ax.set_xticks(
        angles,
        [
            FEATURE_LABELS[f].replace(" ", "\n", 1)
            if len(FEATURE_LABELS[f]) > 12
            else FEATURE_LABELS[f]
            for f in RADAR_FEATURES
        ],
        fontsize=7,
    )
    ax.tick_params(axis="x", pad=4)
    ax.grid(alpha=0.35, linewidth=0.5)
    handles = []
    for role, color, line, label in [
        (
            "recorded_reference",
            POSITION_COLORS[player[TARGET]],
            "--",
            f"{POSITION_LABELS[player[TARGET]]} training mean",
        ),
        (
            "alternative_reference",
            POSITION_COLORS[alternative],
            ":",
            f"{POSITION_LABELS[alternative]} training mean",
        ),
        ("player", "#202630", "-", "Selected player-match"),
    ]:
        values = (
            d["case_profile"]
            .query("role == @role")
            .set_index("feature")
            .loc[RADAR_FEATURES]
            .training_percentile_mean.to_numpy()
        )
        (handle,) = ax.plot(
            np.r_[angles, angles[0]],
            np.r_[values, values[0]],
            color=color,
            linestyle=line,
            linewidth=1.6,
            marker="o",
            markersize=2,
            label=label,
        )
        handles.append(handle)
    fig.text(0.04, 0.76, "(a) Training-percentile profile", fontsize=9, fontweight="bold")
    fig.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.095), frameon=False, fontsize=7
    )
    ax = fig.add_axes([0.59, 0.27, 0.37, 0.43])
    y = np.arange(7)
    for i, name in enumerate(MODEL_NAMES):
        p = (
            d["case_probabilities"]
            .query("model == @name")
            .set_index("position")
            .loc[POSITION_ORDER]
            .probability
        )
        bars = ax.barh(
            y + (i - 0.5) * 0.34,
            p * 100,
            height=0.32,
            color=MODEL_COLORS[name],
            label="LR (raw)" if i == 0 else "RF (sigmoid)",
        )
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in p], padding=2, fontsize=6.5)
    ax.set_yticks(y, SHORT)
    ax.invert_yaxis()
    for label, position in zip(ax.get_yticklabels(), POSITION_ORDER):
        label.set_color(POSITION_COLORS[position])
        label.set_fontweight("bold")
    ax.set_xlim(0, 109)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Model class probability (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.20), ncols=1, frameon=False)
    fig.text(0.56, 0.76, "(b) App-selected probabilities", fontsize=9, fontweight="bold")
    footer(
        fig,
        "StatsBomb · Original holdout case; training-only references. Compatibility is not adaptation success.",
    )
    save_figure(fig, out, "fig06_player_case", checks)


def validate_exports(directory, checks):
    for name in checks:
        path = directory / f"{name}.png"
        with Image.open(path) as image:
            expected = tuple(round(v * 300) for v in SPECS[name])
            if image.size != expected:
                raise ValueError(
                    f"Unexpected figure dimensions: {name}: {image.size} != {expected}"
                )
            if not all(abs(v - 300) < 0.1 for v in image.info.get("dpi", (0, 0))):
                raise ValueError("Missing 300 DPI export metadata")
            image.verify()
        pdf = directory / f"{name}.pdf"
        if not pdf.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF: {pdf}")
        checks[name]["png_and_pdf_readable"] = True


def write_manifest(d, out, checks, capture, repeats):
    descriptions = {
        "fig01_position_profiles": (
            PROFILE_METRICS,
            len(d["observations"]),
            "Mean of full-cohort z-scores using saved training median/mean/population SD; no missing cells in these ten indicators.",
        ),
        "fig02_variation_pca": (
            FEATURES,
            len(d["observations"]),
            "Raw observed per-90 boxplots; training-fitted LR preprocessing and PCA (full SVD), projecting the full cohort. Explained variance is from training. No outlier removal.",
        ),
        "fig03_confusion_matrices": (
            FEATURES,
            len(d["test"]),
            "Original fitted tuned raw pipelines; counts labelled, within-actual-class percentages coloured.",
        ),
        "fig04_class_metrics_importance": (
            FEATURES,
            len(d["test"]),
            f"Original fitted tuned raw pipelines; macro-F1 permutation importance, {repeats} repeats, mean and population SD across permutations; not a confidence interval.",
        ),
        "fig05_coefficients_similarity": (
            d["coefficient_features"],
            len(d["observations"]),
            "12 largest maximum-absolute fitted coefficients displayed, all 30 exported; per training SD. Cosines use the same ten-feature standardized mean profiles as Figure 1; full [-1,1] scale.",
        ),
        "fig06_player_case": (
            RADAR_FEATURES,
            1,
            "App-selected LR raw/RF sigmoid probabilities. Radar uses pooled-training empirical midrank percentiles, then means of per-observation percentiles for each training position; no clipping or fitting on holdout.",
        ),
        "fig07_application": (
            FEATURES,
            1,
            "Actual locally served unmodified Streamlit application; native UI selection and screenshot crops. Screenshot PDF embeds a raster image.",
        ),
    }
    limits = [
        "Same-tournament classification; no measured adaptation-success outcome.",
        "No player overlap, but all 64 matches are shared between partitions; repeated appearances are not independent.",
        "Original holdout was already examined during Week 9; small minority classes and no external/temporal evaluation.",
        "Coordinate units are normalized 0-100, not metres; per-90 exposure includes added time.",
        "Correlated predictors can dilute marginal permutation importance; permutation SD is conditional on this holdout.",
        "Mean profile similarity is not evidence that an individual can successfully change position.",
    ]
    figures = []
    for name, (features, n, preprocessing) in descriptions.items():
        models = ["outputs/models/week10/logistic_regression.joblib"]
        if name not in {
            "fig01_position_profiles",
            "fig02_variation_pca",
            "fig05_coefficients_similarity",
        }:
            models.append("outputs/models/week10/random_forest.joblib")
        figures.append(
            dict(
                filename=name + ".png",
                pdf_filename=name + ".pdf",
                status="generated" if name in checks else "blocked",
                source_dataset="outputs/models/week10/observations.parquet",
                upstream_dataset="data/processed/research/events_player_match_clean.parquet",
                model_artifacts=models,
                observations=n,
                training_observations=len(d["train"]),
                position_categories=POSITION_ORDER,
                selected_features=features,
                similarity_features=PROFILE_METRICS
                if name == "fig05_coefficients_similarity"
                else None,
                preprocessing=preprocessing,
                random_seed=SEED,
                dimensions_inches=SPECS[name],
                dpi=300,
                known_limitations=limits,
                validation=checks.get(name),
            )
        )
    row = d["case"]
    metadata = {
        k: row[k]
        for k in [
            "observation_id",
            "display_name",
            GROUP,
            "match_id",
            "match_date",
            "team",
            "opponent",
            TARGET,
            "minutes_played",
            "dominant_position_share",
            "partition",
        ]
    }
    metadata.update(
        alternative=d["alternative"],
        selection_rule=CASE_RULE,
        candidate_count=int(d["case_candidates"].qualifies.sum()),
        logit_comparison=d["case_logit"],
    )
    manifest = dict(
        schema_version=1,
        figures=figures,
        validation=d["audit"],
        player_case=metadata,
        application_capture=capture,
        model_selection=d["selection"],
        position_names=POSITION_NAMES,
        position_abbreviations={p: POSITION_LABELS[p] for p in POSITION_ORDER},
        position_colors=POSITION_COLORS,
        position_mapping="config/positions.yaml",
        model_input_features=FEATURES,
        profile_features=PROFILE_METRICS,
        coefficient_features_after_preprocessing=list(d["coefficients"].columns),
        figure02_boxplot_features=BOX_FEATURES,
        permutation_repeats=repeats,
        python=platform.python_version(),
        packages={
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib",
                "matplotlib",
                "Pillow",
                "streamlit",
                "plotly",
            ]
        },
        source_hashes=d["configuration"]["input_sha256"],
        model_artifact_hashes=d["manifest"]["files"],
        code_hashes={
            p.relative_to(d["root"]).as_posix(): sha256(p)
            for p in [
                d["root"] / "scripts/generate_report_figures.py",
                *sorted((d["root"] / "src/positional_adaptability/visualization").glob("*.py")),
            ]
        },
        tables={
            p.relative_to(out).as_posix(): {"sha256": sha256(p), "rows": len(pd.read_csv(p))}
            for p in sorted((out / "tables").glob("*.csv"))
        },
        generated_file_hashes={
            p.name: sha256(p) for p in sorted(out.iterdir()) if p.suffix in {".png", ".pdf", ".md"}
        },
    )
    write_json(out / "figure_manifest.json", manifest)
    return manifest


def package_outputs(out, manifest):
    """An explicit allowlist excludes models, raw data, caches and credentials."""
    files = [out / "figure_manifest.json", out / "report_figure_findings.md"]
    files.extend(out / name for name in manifest["tables"])
    for figure in manifest["figures"]:
        if figure["status"] == "generated":
            files.extend(out / figure[k] for k in ["filename", "pdf_filename"])
    archive = out.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(files):
            zipped.write(path, arcname="report_figures/" + path.relative_to(out).as_posix())
    with zipfile.ZipFile(temporary) as zipped:
        if zipped.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    temporary.replace(archive)
    return archive


def run(root=ROOT, output_dir=None, repeats=30, capture_application=True):
    from positional_adaptability.visualization.report_findings import write_findings

    root = Path(root).resolve()
    out = Path(output_dir).resolve() if output_dir else root / "outputs/report_figures"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure_manifest.json").unlink(missing_ok=True)
    for extension in ["png", "pdf"]:
        (out / f"fig07_application.{extension}").unlink(missing_ok=True)
    print("Auditing original inputs, cohort, labels, splits and saved models...", flush=True)
    data = load_verified_experiment(root)
    describe_cohort(data)
    evaluate_saved_models(data, repeats)
    build_case(data)
    export_tables(data, out / "tables")
    checks = {}
    with plt.rc_context(STYLE):
        for plot in [
            plot_profiles,
            plot_variation,
            plot_confusion,
            plot_metrics,
            plot_coefficients,
            plot_case,
        ]:
            print(f"Rendering {plot.__name__}...", flush=True)
            plot(data, out, checks)
        if capture_application:
            from positional_adaptability.visualization.application_capture import capture

            screenshot = capture(root, out, data["case"])
        else:
            screenshot = {"status": "not_requested", "reason": "--skip-application was supplied"}
        if screenshot["status"] == "captured":
            checks["fig07_application"] = {
                "dimensions_inches": list(SPECS["fig07_application"]),
                "all_artist_bounds_inside_canvas": True,
            }
    validate_exports(out, checks)
    write_findings(data, out, screenshot)
    manifest = write_manifest(data, out, checks, screenshot, repeats)
    archive = package_outputs(out, manifest)
    print(
        data["comparison"][["model", "variant", "purpose", "accuracy", "macro_f1"]].to_string(
            index=False
        ),
        flush=True,
    )
    print(
        f"Case: {data['case'].display_name}; {data['case'].observation_id}; alternative {data['alternative']}",
        flush=True,
    )
    print(f"Deliverables: {out}\nArchive: {archive}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Isolated destination; defaults to outputs/report_figures"
    )
    parser.add_argument(
        "--permutation-repeats", type=int, default=30, help="At least 20; default 30"
    )
    parser.add_argument(
        "--skip-application",
        action="store_true",
        help="Generate six plots; explicitly record screenshot as omitted",
    )
    args = parser.parse_args()
    if args.permutation_repeats < 20:
        parser.error("--permutation-repeats must be at least 20")
    run(
        output_dir=args.output_dir,
        repeats=args.permutation_repeats,
        capture_application=not args.skip_application,
    )
