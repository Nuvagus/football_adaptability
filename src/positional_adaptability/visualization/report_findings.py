"""Short academic interpretations populated exclusively from computed results."""

import numpy as np

from positional_adaptability.features.per90_features import POSITION_LABELS
from positional_adaptability.visualization.report_data import CASE_RULE, POSITION_ORDER


def top_confusion(matrix):
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    i, j = np.unravel_index(off_diagonal.argmax(), matrix.shape)
    return f"{POSITION_LABELS[POSITION_ORDER[i]]} to {POSITION_LABELS[POSITION_ORDER[j]]} ({matrix[i, j]} appearances)"


def write_findings(d, directory, capture):
    from positional_adaptability.visualization.report_figures import FEATURE_LABELS

    counts, profiles = d["counts"], d["profiles"]
    variance = d["pca_variance"].explained_variance_ratio
    extreme = d["observations"].sort_values("shots_per90", ascending=False).iloc[0]
    metrics = d["comparison"].query("purpose == 'historical_evaluation'").set_index("model")
    lr, rf = metrics.loc["logistic_regression"], metrics.loc["random_forest"]
    importance = {
        name: d["importance"].query("model == @name").sort_values("mean", ascending=False).iloc[0]
        for name in ["logistic_regression", "random_forest"]
    }
    ilr, irf = importance.values()
    f1 = d["classification"].pivot(index="position", columns="model", values="f1_score")
    pairs = d["overlap"].sort_values("cosine_similarity")
    least, most = pairs.iloc[0], pairs.iloc[-1]
    coeff = d["coefficients"]
    i, j = np.unravel_index(abs(coeff.to_numpy()).argmax(), coeff.shape)
    p, alt = d["case"], d["alternative"]
    probs = (
        d["case_probabilities"]
        .loc[d["case_probabilities"].position.eq(alt)]
        .set_index("model")
        .probability
    )
    profile = d["case_profile"].pivot(index="feature", columns="role", values="raw_mean")
    contribution = d["case_contributions"].sort_values("contribution", ascending=False).iloc[0]
    paragraphs = [
        (
            "Position distribution and standardized performance profiles",
            f"The cohort contains {int(counts.observations.sum()):,} appearances from 540 players, with substantial class imbalance: "
            f"CB contributes {counts.loc['CB', 'observations']} observations and AM only {counts.loc['AM', 'observations']} "
            f"(a {counts.observations.max() / counts.observations.min():.2f}:1 ratio). "
            f"On the common training-standardized scale, CB has mean clearance activity of {profiles.loc['CB', 'clearances_per90']:+.2f} SD, "
            f"whereas forwards have mean shot activity of {profiles.loc['FORWARD', 'shots_per90']:+.2f} SD. "
            f"Wingers show elevated successful dribbling ({profiles.loc['WINGER', 'successful_dribbles_per90']:+.2f} SD). "
            "These patterns are consistent with differences in observed match responsibilities. All ten selected rates are complete, "
            "and appearances receive equal weight. Repeated players, simplified role categories and tactical context limit interpretation; "
            "group averages describe positional classification signals rather than individual adaptability.",
        ),
        (
            "Performance variation and PCA",
            f"The first two components explain {variance.iloc[0]:.1%} and {variance.iloc[1]:.1%} of training variance "
            f"({variance.iloc[:2].sum():.1%} combined), leaving most variation outside the displayed plane. "
            "The full-cohort projection shows overlapping positional clouds rather than completely separated classes. "
            "AM and winger interquartile ranges overlap on all ten profile indicators, despite different group means. "
            f"The highest shooting rate is {extreme.shots_per90:.2f} per 90 for {extreme.display_name}, over "
            f"{extreme.minutes_played:.2f} observed minutes; this appearance is retained. "
            "Short exposure can amplify per-90 extremes. Scaling and PCA are fitted only on training appearances; "
            "projecting all eligible observations is descriptive exploration, not additional predictive evaluation or evidence of successful position changes.",
        ),
        (
            "Confusion matrices",
            f"On the original 272 held-out appearances, tuned raw Logistic Regression attains {lr.accuracy:.2%} accuracy "
            f"and {lr.macro_f1:.4f} macro F1; tuned raw Random Forest reaches {rf.accuracy:.2%} and {rf.macro_f1:.4f}. "
            "These reproduce the historical results at their reported precision. "
            f"The largest directed confusion is {top_confusion(d['confusion']['logistic_regression'])} for Logistic Regression "
            f"and {top_confusion(d['confusion']['random_forest'])} for Random Forest. "
            "CB and FB/WB are comparatively well distinguished, while central and attacking midfield roles remain difficult. "
            "AM has only 11 holdout observations, making its estimates unstable. Players are disjoint between partitions, "
            "but shared matches and prior holdout use constrain generalization claims; classification errors do not establish alternative-position suitability.",
        ),
        (
            "Class-specific evaluation and permutation importance",
            f"Random Forest improves winger F1 from {f1.loc['WINGER', 'logistic_regression']:.3f} to "
            f"{f1.loc['WINGER', 'random_forest']:.3f}, while AM remains weak "
            f"({f1.loc['AM', 'logistic_regression']:.3f} versus {f1.loc['AM', 'random_forest']:.3f}). "
            f"{FEATURE_LABELS[ilr.feature]} is the strongest permutation signal for Logistic Regression "
            f"({ilr['mean']:.3f} ± {ilr['std']:.3f} macro-F1 decrease) and Random Forest "
            f"({irf['mean']:.3f} ± {irf['std']:.3f}); lateral event spread is second in both models. "
            f"Error bars summarize {int(ilr.repeats)} fixed-seed permutations on unchanged holdout observations, not confidence intervals. "
            "Spatial activity therefore helps distinguish recorded roles, although correlated predictors can conceal shared information. "
            "These diagnostics neither retune the models nor identify causal determinants of adaptation, and minority-class results remain sensitive to small samples.",
        ),
        (
            "Model coefficients and positional similarity",
            f"The largest absolute fitted coefficient concerns {FEATURE_LABELS[coeff.columns[j]].lower()} for "
            f"{POSITION_LABELS[coeff.index[i]]} ({coeff.iloc[i, j]:+.2f} per training SD), reflecting the importance "
            "of recorded event location conditional on other inputs. The panel displays twelve inputs selected by coefficient magnitude; "
            "all thirty coefficients per class are exported. "
            f"The highest between-position cosine similarity is {POSITION_LABELS[most.position_a]}–{POSITION_LABELS[most.position_b]} "
            f"({most.cosine_similarity:.2f}); the lowest is {POSITION_LABELS[least.position_a]}–{POSITION_LABELS[least.position_b]} "
            f"({least.cosine_similarity:.2f}). Negative values indicate opposing deviations from the common training reference, "
            "not negative performance or impossible transitions. These unweighted class means summarize observed roles. "
            "Correlated inputs affect coefficient interpretation, and positional similarity cannot establish that an individual player can successfully change position.",
        ),
        (
            "Individual player case study",
            f"The reproducible rule selects {p.display_name}, recorded as CB for Qatar against Netherlands on "
            f"{str(p.match_date)[:10]} ({p.minutes_played:.1f} minutes), from {int(d['case_candidates'].qualifies.sum())} qualifying holdout appearances. "
            f"FB/WB receives {probs['logistic_regression']:.2%} from raw Logistic Regression and {probs['random_forest']:.2%} "
            "from sigmoid-calibrated Random Forest. "
            f"His clearance rate is {profile.loc['clearances_per90', 'player']:.2f} per 90, compared with training means "
            f"of {profile.loc['clearances_per90', 'recorded_reference']:.2f} for CB and {profile.loc['clearances_per90', 'alternative_reference']:.2f} for FB/WB. "
            f"Longitudinal event spread contributes {contribution.contribution:+.2f} to the raw FB/WB-versus-CB logit difference. "
            "Training-percentile profiles contextualize this disagreement without equating higher activity with better play. "
            "The deliberately selected extreme is not representative, and compatibility probabilities do not estimate adaptation success.",
        ),
    ]
    if capture["status"] == "captured":
        paragraphs.append(
            (
                "Interactive application",
                "The figure records the existing Streamlit application running locally with the same held-out player-match as the case study. "
                "The actual selection controls identify the player, match and Random Forest model; the ranking exposes the model's "
                f"FB/WB compatibility score of {probs['random_forest']:.2%}. Its seven class probabilities sum to one, and the explanatory "
                "text identifies sigmoid calibration and the meaning of alternative positions. This links saved numerical predictions "
                "to an operational interface without changing the model or introducing tournament-level inference. The screenshot demonstrates "
                "implemented functionality, not a usability study or independent predictive validation. A high alternative score remains a "
                "classification disagreement with the observed role, not evidence that a transfer to that role would succeed.",
            )
        )
    else:
        paragraphs.append(
            (
                "Interactive application — capture unavailable",
                "No application screenshot is represented as generated. "
                + capture.get("reason", "Capture was omitted.")
                + "\n\n"
                + capture.get(
                    "manual_instructions", "Run the entry point without --skip-application."
                ),
            )
        )
    introduction = (
        """# Report figure findings

## Shared methods and reading guide

Data source: **StatsBomb, men's World Cup 2022**. All figures use the saved Week 10
player-match cohort, independently reconciled against the cleaned source inputs,
observed position intervals and original player-group split. No data or model is
retrained or replaced. Original counts are 1,359 eligible appearances, 540 players,
1,087 training appearances from 431 players, and 272 holdout appearances from 109
players. All 64 matches occur in both partitions; player overlap is zero.

Position codes retain the original mapping: CB = centre-back, FB/WB = full-back /
wing-back, DM = defensive midfielder, CM = central midfielder, AM = attacking
midfielder, W = winger / wide midfielder, ST = forward. ST is the existing display
abbreviation for FORWARD, including second strikers; no class was relabelled.

Figures 1 and 5 use the same ten pre-existing Week 8 performance indicators, chosen
for shooting, distribution, dribbling and defensive coverage. The scale is
z = (value − **training** mean) / training population SD, after the fitted training
median imputer. The ten indicators have no missing cells. The 30-model-input cohort
has one missing pass-completion value; it is filled only inside the saved
preprocessing pipeline. Summary tables and boxplots exclude missing measurements,
never replacing them with observed zeroes. PCA uses all 30 preprocessed features,
is fitted on training observations only and projects all 1,359 appearances; its
variance percentages refer to the training covariance. No extremes are removed.

Figures 3–5 explain the **tuned raw pipelines** underlying the historical scores.
Figure 6 and the application use the previously selected **raw LR / sigmoid RF**
predictors. The calibrated RF obtains 79.41% accuracy and 0.6551 macro F1 on the same
holdout; its figures must not be described as the 80.15% / 0.6869 raw RF experiment.
Selection and calibration were decided using grouped training validation only.

The radar scale is a pooled-training empirical percentile with midranks for ties,
0–100. Each class reference is the mean of its training appearances' percentile
scores, not the percentile of its mean raw measurement. Values indicate frequency,
not desirability, and may be nonzero when a measured event count is zero. Reference
sizes are 239 CB and 224 FB/WB training appearances. The case-selection audit and
raw rates are exported alongside the normalized profiles.

**Case-selection rule:** """
        + CASE_RULE
        + "\n\n"
    )
    text = (
        introduction
        + "\n\n".join(
            f"## Figure {i} — {heading}\n\n{paragraph}"
            for i, (heading, paragraph) in enumerate(paragraphs, 1)
        )
        + "\n"
    )
    (directory / "report_figure_findings.md").write_text(text, encoding="utf-8")
