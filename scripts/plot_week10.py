"""Create a presentation figure from saved Week 10 evaluation outputs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from positional_adaptability.core import ROOT
from positional_adaptability.dashboard.data import MODEL_NAMES


def main():
    metrics = pd.read_csv(ROOT / "outputs/reports/week10/test_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    variants = ["baseline", "tuned_raw", "tuned_sigmoid"]
    colors = ["#93A4B5", "#147D64", "#4677BE"]
    labels = ["Week 9 baseline", "Tuned raw", "Tuned + sigmoid"]
    x = np.arange(len(MODEL_NAMES))
    for axis, metric, title in zip(
        axes,
        ["macro_f1", "log_loss"],
        ["Macro F1 (higher is better)", "Log loss (lower is better)"],
    ):
        for i, (variant, color, label) in enumerate(zip(variants, colors, labels)):
            values = (
                metrics[metrics.variant.eq(variant)]
                .set_index("model")
                .loc[list(MODEL_NAMES), metric]
            )
            bars = axis.bar(x + (i - 1) * 0.25, values, 0.23, color=color, label=label)
            axis.bar_label(bars, fmt="%.3f", fontsize=8)
        axis.set_xticks(x, list(MODEL_NAMES.values()))
        axis.set_title(title)
        axis.set_ylim(0, 1)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Observed-position classification · 272 held-out player-matches", fontsize=14)
    fig.text(
        0.5,
        -0.025,
        "Data: StatsBomb World Cup 2022. These metrics do not validate positional adaptation.",
        ha="center",
        fontsize=9,
    )
    folder = ROOT / "outputs/figures/week10"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
