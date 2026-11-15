"""Descriptive evidence and exact local linear score decompositions."""

import numpy as np
import pandas as pd

from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET, select_features


def feature_label(feature):
    special = {
        "pass_completion_pct": "Pass completion (%)",
        "average_x": "Mean event x (0–100)",
        "average_y": "Mean event y (0–100)",
        "x_std": "Event x spread (0–100 units)",
        "y_std": "Event y spread (0–100 units)",
        "xg_per90": "Expected goals / 90",
        "carry_distance_per90": "Carry distance (normalized units) / 90",
    }
    return special.get(feature, feature.replace("_per90", " / 90").replace("_", " ").capitalize())


def reference_statistics(training):
    """Unweighted player-match distributions; missing cells never become zero."""
    if training.empty or not training.partition.eq("train").all():
        raise ValueError("Reference profiles require training observations only")
    select_features(training)
    rows = []
    for position, group in training.groupby(TARGET):
        for feature in FEATURES:
            s = group[feature].dropna()
            rows.append(
                {
                    "position": position,
                    "feature": feature,
                    "count": len(s),
                    "players": group.loc[s.index, GROUP].nunique(),
                    "mean": s.mean(),
                    "median": s.median(),
                    "std": s.std(ddof=1),
                    "p10": s.quantile(0.1),
                    "p25": s.quantile(0.25),
                    "p75": s.quantile(0.75),
                    "p90": s.quantile(0.9),
                }
            )
    return pd.DataFrame(rows)


def compare_profile(observation, training, position):
    """Exclude every appearance of the selected player from their reference.

    Percentiles use midranks for ties. They describe frequency, not desirability.
    No imputed value is presented as an actual observed statistic.
    """
    if len(observation) != 1 or not training.partition.eq("train").all():
        raise ValueError("Expected one observation and training-only references")
    player = observation.iloc[0]
    group = training[training[TARGET].eq(position) & training[GROUP].ne(player[GROUP])]
    if group.empty:
        raise ValueError("No independent training reference for this position")
    stats = reference_statistics(group).set_index("feature")
    rows = []
    for feature in FEATURES:
        value = player[feature]
        s = group[feature].dropna()
        ref = stats.loc[feature]
        percentile = (
            np.nan
            if pd.isna(value) or s.empty
            else 100 * ((s < value).sum() + 0.5 * (s == value).sum()) / len(s)
        )
        rows.append(
            {
                "feature": feature,
                "label": feature_label(feature),
                "player_value": value,
                **ref.drop("position").to_dict(),
                "difference_from_median": value - ref["median"],
                "percentile": percentile,
                "small_sample": ref["players"] < 20 or ref["count"] < 30,
            }
        )
    return pd.DataFrame(rows)


def descriptive_sentences(comparison, features=None, limit=3):
    evidence = comparison if features is None else comparison[comparison.feature.isin(features)]
    texts = []
    for row in evidence.itertuples():
        if pd.isna(row.player_value) or pd.isna(row.median):
            continue
        direction = (
            "above"
            if row.player_value > row.median
            else "below"
            if row.player_value < row.median
            else "equal to"
        )
        spread = "within" if row.p25 <= row.player_value <= row.p75 else "outside"
        sentence = (
            f"{row.label}: {row.player_value:.2f}, {direction} the position median of {row.median:.2f}; "
            f"{spread} its middle 50% ({row.p25:.2f}–{row.p75:.2f}). "
            f"Reference: {int(row.count)} appearances, {int(row.players)} players."
        )
        if row.small_sample:
            sentence += " Small reference sample; interpret cautiously."
        texts.append(sentence)
        if len(texts) == limit:
            break
    return texts


def logistic_contributions(pipeline, observation, position, competitor):
    """Exact decomposition of the selected-minus-competing *raw logit*.

    z_j (beta_selected,j - beta_competitor,j) plus intercept difference equals
    log(p_selected / p_competitor) for the uncalibrated multinomial model. When
    a sigmoid wrapper supplies displayed probabilities, these still explain the
    underlying raw score, not the nonlinear calibrated probabilities.
    """
    if position == competitor or len(observation) != 1:
        raise ValueError("Choose distinct classes and exactly one observation")
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    if position not in classes or competitor not in classes:
        raise ValueError("Unknown explanation class")
    x = select_features(observation)
    transformed = pipeline[:-1].transform(x)[0]
    features = list(pipeline[:-1].get_feature_names_out())
    coefficients, intercepts = classifier.coef_, classifier.intercept_
    if len(classes) == 2:
        coefficients = np.vstack([np.zeros_like(coefficients[0]), coefficients[0]])
        intercepts = np.array([0.0, intercepts[0]])
    a, b = classes.index(position), classes.index(competitor)
    values = transformed * (coefficients[a] - coefficients[b])
    intercept = float(intercepts[a] - intercepts[b])
    table = pd.DataFrame(
        {
            "feature": features,
            "label": [feature_label(f) for f in features],
            "transformed_value": transformed,
            "contribution": values,
            "imputed": [bool(x[f].isna().iloc[0]) for f in features],
        }
    )
    table["direction"] = np.where(
        table.contribution > 0,
        "Supports selected position",
        np.where(table.contribution < 0, "Supports competing position", "Neutral"),
    )
    table = table.reindex(table.contribution.abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )
    return table, {
        "intercept_difference": intercept,
        "score_difference": float(values.sum() + intercept),
    }
