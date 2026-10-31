"""Source-separated descriptive summaries and figures for observed positions."""

from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd

from positional_adaptability.features.per90_features import (
    METRIC_LABELS,
    POSITION_LABELS,
    PROFILE_METRICS,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POSITION_ORDER = [p for p in POSITION_LABELS if p not in {"GK", "UNKNOWN"}]


def analyze_positions(frame):
    cohort = frame[frame.eligible_for_positional_analysis].copy()
    if cohort.empty:
        raise ValueError("No eligible observations; positional figures cannot be generated")
    if cohort.source.nunique() != 1:
        raise ValueError("Positional comparisons must use a single provider")
    counts = (
        cohort.groupby("normalized_position")
        .agg(
            player_match_observations=("player_id", "size"),
            unique_players=("canonical_player_id", "nunique"),
            total_minutes=("minutes_played", "sum"),
        )
        .reindex(POSITION_ORDER)
        .dropna(subset=["player_match_observations"])
    )
    positions = counts.index.tolist()
    rows, scaling, separation = [], [], []
    z = pd.DataFrame(index=cohort.index)
    for metric in PROFILE_METRICS:
        values = cohort[metric].dropna()
        mean, std = values.mean(), values.std(ddof=0)
        valid_scale = pd.notna(std) and std > 0
        z[metric] = (cohort[metric] - mean) / std if valid_scale else np.nan
        scaling.append(
            {
                "metric": metric,
                "valid_observations": len(values),
                "mean": mean,
                "population_std": std,
                "status": "standardized" if valid_scale else "missing_or_constant",
            }
        )
        for position in positions:
            g = cohort[cohort.normalized_position.eq(position)]
            s = g[metric].dropna()
            rows.append(
                {
                    "source": cohort.source.iloc[0],
                    "normalized_position": position,
                    "metric": metric,
                    "eligible_observations": len(g),
                    "valid_observations": len(s),
                    "players_with_valid_values": g.loc[
                        g[metric].notna(), "canonical_player_id"
                    ].nunique(),
                    "missing_percent": 100 * g[metric].isna().mean(),
                    "median": s.median() if len(s) else np.nan,
                    "q1": s.quantile(0.25),
                    "q3": s.quantile(0.75),
                    "minimum": s.min(),
                    "maximum": s.max(),
                }
            )
        measured = cohort.dropna(subset=[metric])
        overall = measured[metric].mean()
        ss_total = ((measured[metric] - overall) ** 2).sum()
        grouped = measured.groupby("normalized_position")[metric]
        ss_between = sum(len(v) * (v.mean() - overall) ** 2 for _, v in grouped)
        separation.append(
            {
                "metric": metric,
                "valid_observations": len(measured),
                "descriptive_eta_squared": ss_between / ss_total if ss_total > 0 else np.nan,
            }
        )
    z["normalized_position"] = cohort.normalized_position
    heatmap = z.groupby("normalized_position")[PROFILE_METRICS].median().reindex(positions)
    summary = pd.DataFrame(rows)
    overlap = []
    for left, right in combinations(positions, 2):
        pair = heatmap.loc[[left, right]].dropna(axis=1)
        # Only compare all ten dimensions: no missing-as-zero profiles.
        rms = (
            np.sqrt(((pair.loc[left] - pair.loc[right]) ** 2).mean())
            if len(pair.columns) == len(PROFILE_METRICS)
            else np.nan
        )
        n_overlap, comparable = 0, 0
        for metric in PROFILE_METRICS:
            q = summary[summary.metric.eq(metric)].set_index("normalized_position")
            a, b = q.loc[left], q.loc[right]
            if pd.notna(a.q1) and pd.notna(b.q1):
                comparable += 1
                n_overlap += int(max(a.q1, b.q1) <= min(a.q3, b.q3))
        overlap.append(
            {
                "position_a": left,
                "position_b": right,
                "rms_standardized_median_distance": rms,
                "overlapping_iqr_metrics": n_overlap,
                "compared_metrics": comparable,
            }
        )
    return {
        "cohort": cohort,
        "counts": counts,
        "summary": summary,
        "heatmap": heatmap,
        "scaling": pd.DataFrame(scaling),
        "separation": pd.DataFrame(separation).sort_values(
            "descriptive_eta_squared", ascending=False
        ),
        "overlap": pd.DataFrame(overlap).sort_values("rms_standardized_median_distance"),
    }


def plot_positions(analysis, directory, logo_path=None):
    directory.mkdir(parents=True, exist_ok=True)
    cohort, counts = analysis["cohort"], analysis["counts"]
    positions = counts.index.tolist()
    ticks = [POSITION_LABELS[p] for p in positions]
    source = cohort.source.iloc[0]
    label = f"{source.title()} | {len(cohort):,} eligible outfield player-match observations"
    files = []

    def save(fig, name):
        fig.text(
            0.03,
            0.025,
            label + "\nRepeated players; metric-specific n shown. Missing values excluded.",
            fontsize=8,
            color="#414b56",
        )
        if logo_path is not None and logo_path.exists():
            ax_logo = fig.add_axes([0.81, 0.012, 0.16, 0.06])
            ax_logo.imshow(plt.imread(logo_path))
            ax_logo.axis("off")
        fig.savefig(directory / name, dpi=170, facecolor="white")
        plt.close(fig)
        files.append(name)

    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, column, title in zip(
            axes,
            ["player_match_observations", "unique_players"],
            ["Eligible player-match observations", "Distinct players within each position"],
        ):
            bars = ax.bar(ticks, counts[column], color="#287d8e")
            ax.bar_label(bars, labels=[str(int(x)) for x in counts[column]], padding=3)
            ax.set_title(title)
            ax.set_ylabel(
                "Player-match observations"
                if column.startswith("player_match")
                else "Players (may occur in multiple positions)"
            )
            ax.set_ylim(0, counts[column].max() * 1.17)
        fig.suptitle("Positional distribution", fontsize=16)
        fig.tight_layout(rect=[0, 0.15, 1, 0.93])
        save(fig, "week8_positional_distribution.png")

        selected = [
            "shots_per90",
            "completed_passes_per90",
            "tackles_per90",
            "successful_dribbles_per90",
            "key_passes_per90",
            "clearances_per90",
        ]
        for chart in ["medians", "boxplots"]:
            fig, axes = plt.subplots(2, 3, figsize=(15, 9))
            for ax, metric in zip(axes.flat, selected):
                summary = (
                    analysis["summary"][analysis["summary"].metric.eq(metric)]
                    .set_index("normalized_position")
                    .reindex(positions)
                )
                tick_labels = [
                    f"{POSITION_LABELS[p]}\nn={int(summary.loc[p, 'valid_observations'])}"
                    for p in positions
                ]
                if chart == "medians":
                    bars = ax.bar(np.arange(len(positions)), summary["median"], color="#287d8e")
                    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
                    for i, row in enumerate(summary.itertuples()):
                        if row.valid_observations == 0:
                            ax.text(i, 0, "NA", ha="center")
                    ax.margins(y=0.18)
                else:
                    arrays = [
                        cohort.loc[cohort.normalized_position.eq(p), metric].dropna().to_numpy()
                        for p in positions
                    ]
                    ax.boxplot(
                        arrays,
                        positions=np.arange(len(positions)),
                        patch_artist=True,
                        boxprops={"facecolor": "#a6d4d8"},
                        medianprops={"color": "#155363"},
                        flierprops={"markersize": 2, "alpha": 0.4},
                    )
                ax.set_xticks(np.arange(len(positions)), tick_labels, fontsize=8)
                ax.set_title(METRIC_LABELS[metric])
                ax.set_ylabel("Median count per 90" if chart == "medians" else "Count per 90")
                ax.grid(axis="y", alpha=0.2)
                ax.set_axisbelow(True)
            fig.suptitle(
                "Median performance by position"
                if chart == "medians"
                else "Performance distributions (all outliers retained)",
                fontsize=16,
            )
            fig.tight_layout(rect=[0, 0.10, 1, 0.95])
            save(fig, f"week8_per90_{chart}.png")

        heat = analysis["heatmap"]
        fig, ax = plt.subplots(figsize=(14, 7))
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#d4d4d4")
        finite = heat.to_numpy()[np.isfinite(heat.to_numpy())]
        limit = max(1.0, abs(finite).max()) if finite.size else 1.0
        im = ax.imshow(
            np.ma.masked_invalid(heat.to_numpy()), aspect="auto", cmap=cmap, vmin=-limit, vmax=limit
        )
        ax.set_xticks(
            range(len(PROFILE_METRICS)),
            [METRIC_LABELS[m] for m in PROFILE_METRICS],
            rotation=35,
            ha="right",
        )
        ax.set_yticks(
            range(len(positions)),
            [
                f"{POSITION_LABELS[p]} (n={int(counts.loc[p, 'player_match_observations'])})"
                for p in positions
            ],
        )
        for i in range(len(heat)):
            for j in range(len(heat.columns)):
                value = heat.iloc[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}" if pd.notna(value) else "NA",
                    ha="center",
                    va="center",
                    color="white" if pd.notna(value) and abs(value) > 0.65 * limit else "black",
                    fontsize=9,
                )
        ax.set_title(
            "Median standardized positional profiles\nz = (observation − cohort mean) / cohort population SD; grey = unavailable"
        )
        fig.colorbar(im, ax=ax, label="Median z-score (within this provider/cohort)")
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        save(fig, "week8_positional_heatmap.png")
    return files
