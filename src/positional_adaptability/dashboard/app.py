"""Streamlit presentation layer. Training never runs in the application."""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from positional_adaptability.core import ROOT
from positional_adaptability.dashboard.data import (
    MODEL_NAMES,
    POSITION_NAMES,
    get_observation,
    load_artifacts,
    player_options,
    rank_positions,
)
from positional_adaptability.dashboard.explanations import (
    compare_profile,
    descriptive_sentences,
    feature_label,
    logistic_contributions,
)
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET

GREEN, BLUE, RED = "#147D64", "#4677BE", "#C45656"
DEFAULT_FEATURES = [
    "passes_per90",
    "pass_completion_pct",
    "shots_per90",
    "tackles_per90",
    "interceptions_per90",
    "successful_dribbles_per90",
    "pressures_per90",
    "average_x",
]


@st.cache_resource(show_spinner="Loading verified models and player observations…")
def cached_artifacts(outputs, manifest_stamp):
    return load_artifacts(outputs)


def read_report(data, name):
    return pd.read_csv(data["outputs"] / "reports/week10" / name)


def chart(figure):
    figure.update_layout(
        font=dict(family="Arial", color="#192C3D"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=15, t=20, b=15),
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def match_label(row):
    date = str(row.get("match_date", "Date unavailable"))[:10]
    team = row.get("team") if pd.notna(row.get("team")) else "Team unavailable"
    opponent = row.get("opponent") if pd.notna(row.get("opponent")) else "Opponent unavailable"
    return f"{date} · {team} vs {opponent} · {POSITION_NAMES[row[TARGET]]} · match {row.match_id}"


def choose_observation(observations, key="primary"):
    players = player_options(observations)
    if players.empty:
        st.info("No eligible players in this selection.")
        return None
    labels = {
        row.canonical_player_id: f"{row.display_name} · {row.canonical_player_id}"
        for row in players.itertuples()
    }
    player_id = st.selectbox(
        "Select player", list(labels), format_func=labels.get, key=f"{key}_player"
    )
    matches = observations[observations[GROUP].eq(player_id)].sort_values(
        ["match_date", "match_id"]
    )
    matches_by_id = matches.set_index("observation_id", drop=False)
    observation_id = st.selectbox(
        "Select match observation",
        list(matches_by_id.index),
        format_func=lambda value: match_label(matches_by_id.loc[value]),
        key=f"{key}_match",
    )
    return get_observation(observations, player_id, observation_id)


def probability_chart(ranking):
    bars = ranking.assign(
        label=ranking.position.map(POSITION_NAMES),
        kind=ranking.recorded.map({True: "Recorded position", False: "Alternative position"}),
    )
    fig = px.bar(
        bars,
        x="probability",
        y="label",
        color="kind",
        orientation="h",
        color_discrete_map={"Recorded position": GREEN, "Alternative position": BLUE},
        text=bars.probability.map(lambda x: f"{x:.1%}"),
        labels={"probability": "Model class probability", "label": "", "kind": ""},
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_layout(height=365, legend=dict(orientation="h", y=1.15))
    return fig


def compare_players(data, available, primary, model_name):
    """Compare two observed matches with the same provider and fitted pipeline."""
    st.subheader("Compare a second player")
    candidates = available[available[GROUP].ne(primary.iloc[0][GROUP])]
    secondary = choose_observation(candidates, key="secondary")
    if secondary is None:
        return
    first, second = primary.iloc[0], secondary.iloc[0]
    if first.source != second.source:
        raise ValueError("Player comparison requires the same reviewed provider")
    st.caption(
        f"{first.display_name}: {POSITION_NAMES[first[TARGET]]}, {first.minutes_played:.1f} minutes. "
        f"{second.display_name}: {POSITION_NAMES[second[TARGET]]}, {second.minutes_played:.1f} minutes. "
        "Each prediction uses its selected match, with identical feature definitions and preprocessing."
    )
    if second.partition == "train":
        st.warning(
            "The second player's predictions are in-sample; this player contributed to training."
        )
    if len(candidates[candidates[GROUP].eq(second[GROUP])]) < 3:
        st.warning("The second player has fewer than three eligible matches; coverage is limited.")
    if secondary[FEATURES].isna().any(axis=None):
        st.warning(
            "Some second-player measurements are missing. The model imputes them; the comparison table preserves missing values."
        )
    comparisons = []
    for row in [primary, secondary]:
        label = f"{row.iloc[0].display_name} ({row.iloc[0][GROUP]})"
        comparisons.append(
            rank_positions(data["models"][model_name]["predictor"], row).assign(player=label)
        )
    fig = px.bar(
        pd.concat(comparisons),
        x="probability",
        y="position",
        color="player",
        orientation="h",
        barmode="group",
        color_discrete_sequence=[GREEN, BLUE],
        labels={"probability": "Model class probability", "position": "", "player": ""},
    )
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_layout(height=420, legend=dict(orientation="h", y=1.2))
    chart(fig)
    st.dataframe(
        pd.DataFrame(
            {
                "Statistic": [feature_label(f) for f in FEATURES],
                "First player match": first[FEATURES].to_numpy(),
                "Second player match": second[FEATURES].to_numpy(),
                "First minus second": (first[FEATURES] - second[FEATURES]).to_numpy(),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Higher statistics are not necessarily better. Missing values stay missing; differences do not establish adaptability."
    )


def explanation(data, observation, ranking, model_name):
    st.subheader("Why does this player fit this position?")
    positions = ranking.position.tolist()
    alternatives = ranking[~ranking.recorded].position.tolist()
    target = st.selectbox(
        "Position to investigate",
        positions,
        index=positions.index(alternatives[0]),
        format_func=POSITION_NAMES.get,
        key="explanation_position",
    )
    training = data["observations"].query("partition == 'train'")
    comparison = compare_profile(observation, training, target)
    n_players, n_rows = int(comparison.players.max()), int(comparison["count"].max())
    st.caption(
        f"Training reference: {n_players} other players, {n_rows} appearances. "
        "All appearances of the selected player are excluded. Repeated matches are not independent players."
    )
    if comparison.small_sample.any():
        st.warning(
            "This reference includes features with fewer than 20 players or 30 appearances. Comparisons are exploratory."
        )
    selected_features = st.multiselect(
        "Statistics to compare",
        FEATURES,
        default=DEFAULT_FEATURES,
        format_func=feature_label,
        key="comparison_features",
    )
    shown = comparison[comparison.feature.isin(selected_features)]
    if not shown.empty:
        fig = px.bar(
            shown.dropna(subset=["percentile"]),
            x="percentile",
            y="label",
            orientation="h",
            labels={"percentile": "Percentile within the position reference", "label": ""},
            color_discrete_sequence=[GREEN],
        )
        fig.add_vline(x=50, line_dash="dot", line_color=BLUE)
        fig.update_xaxes(range=[0, 100])
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=max(260, len(shown) * 38))
        chart(fig)
        st.caption(
            "Descriptive percentiles use observed values and midranks for ties. A high percentile means a higher statistic, not better suitability."
        )
        table = shown[
            [
                "label",
                "player_value",
                "median",
                "mean",
                "std",
                "p25",
                "p75",
                "difference_from_median",
                "percentile",
                "count",
                "players",
            ]
        ].rename(
            columns={
                "label": "Statistic",
                "player_value": "Player match",
                "median": "Position median",
                "mean": "Position mean",
                "std": "Position SD",
                "difference_from_median": "Difference",
                "count": "Appearances",
                "players": "Players",
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        for sentence in descriptive_sentences(comparison, selected_features):
            st.write(sentence)
    st.caption(
        "Missing measurements remain missing in this comparison. Model imputation is separate."
    )
    bundle = data["models"][model_name]
    if model_name == "logistic_regression":
        competitor = st.selectbox(
            "Compare model evidence against",
            [p for p in positions if p != target],
            format_func=POSITION_NAMES.get,
            key="competitor",
        )
        contributions, totals = logistic_contributions(
            bundle["pipeline"], observation, target, competitor
        )
        st.markdown("**Model contribution to the raw class-score difference**")
        st.caption(
            f"{POSITION_NAMES[target]} versus {POSITION_NAMES[competitor]}. "
            "Each value is the standardized (and, if needed, imputed) feature multiplied by the coefficient difference. "
            "Positive values support the selected class relative to this competitor; negative values support the competitor."
        )
        fig = px.bar(
            contributions.head(12),
            x="contribution",
            y="label",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Supports selected position": GREEN,
                "Supports competing position": RED,
                "Neutral": BLUE,
            },
            labels={
                "contribution": "Contribution to raw logit difference",
                "label": "",
                "direction": "",
            },
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=430, showlegend=False)
        chart(fig)
        for sign, label in [
            (1, "Strongest supporting feature"),
            (-1, "Strongest weakening feature"),
        ]:
            evidence = contributions[contributions.contribution * sign > 0]
            if evidence.empty:
                st.write(f"{label}: none with a nonzero contribution relative to this competitor.")
            else:
                row = evidence.iloc[0]
                note = " (uses training-median imputation)" if row.imputed else ""
                st.write(f"{label}: {row.label}, contribution {row.contribution:+.3f}{note}.")
        st.caption(
            f"All {len(contributions)} feature contributions plus intercept difference "
            f"{totals['intercept_difference']:+.3f} = raw score difference {totals['score_difference']:+.3f}. "
            "The chart shows the 12 largest magnitudes; the full table below includes every feature."
        )
        if bundle["probability_method"] == "sigmoid":
            st.info(
                "Displayed probabilities use sigmoid calibration. The additive explanation describes the underlying raw Logistic Regression score, not the calibrated probability."
            )
        with st.expander("All model contributions"):
            st.dataframe(contributions, hide_index=True, width="stretch")
    else:
        st.info(
            "The comparisons above are descriptive evidence. This prototype does not claim a local Random Forest attribution. Global permutation importance is available on Model Performance and cannot explain this individual prediction."
        )


def explorer(data, selection):
    st.title("Football Positional Adaptability Analyzer")
    st.caption("PLAYER EXPLORER · StatsBomb World Cup 2022 · Observed match performance")
    st.info(
        "Compatibility scores describe how a match profile resembles observed position classes. They do not estimate success after a position change."
    )
    left, right = st.columns([2, 1])
    with right:
        model_name = st.selectbox(
            "Prediction model",
            list(MODEL_NAMES),
            index=list(MODEL_NAMES).index(selection["default_model"]),
            format_func=MODEL_NAMES.get,
        )
        heldout_only = st.toggle("Show held-out players only", value=True)
        st.caption(
            "Held-out players were excluded from fitting and tuning. Training-player predictions are labeled when enabled."
        )
    observations = data["observations"]
    available = observations[observations.partition.eq("test")] if heldout_only else observations
    with left:
        observation = choose_observation(available)
    if observation is None:
        return
    row = observation.iloc[0]
    player_matches = observations[observations[GROUP].eq(row[GROUP])]
    st.subheader(row.display_name)
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        [
            "Recorded match position",
            "Eligible match observations",
            "Eligible recorded minutes",
            "Dataset source",
        ],
        [
            POSITION_NAMES[row[TARGET]],
            str(len(player_matches)),
            f"{player_matches.minutes_played.sum():.1f}",
            "StatsBomb",
        ],
    ):
        column.metric(label, value)
    st.caption(
        f"Selected match: {row.minutes_played:.1f} observed minutes · "
        f"{row.dominant_position_share:.1%} dominant-position exposure · "
        f"{int(row.recorded_player_events)} attributable events. "
        "Counts and total minutes cover eligible cached appearances only, including observed added time."
    )
    if row.partition == "train":
        st.warning(
            "This player's observations were used for model fitting. These are in-sample demonstration predictions, not held-out evaluation."
        )
    else:
        st.success("Held-out player: no appearances used in model fitting or tuning.")
    if len(player_matches) < 3:
        st.warning(
            f"Limited coverage: only {len(player_matches)} eligible match observation(s). One match is not a stable estimate of a player's ability."
        )
    if not row.name_available:
        st.warning(
            "No verified display name is available; using the source-qualified player identifier."
        )
    missing = [feature_label(f) for f in FEATURES if pd.isna(row[f])]
    if missing:
        st.warning("Missing measurements imputed by the fitted model: " + ", ".join(missing))
    bundle = data["models"][model_name]
    ranking = rank_positions(bundle["predictor"], observation)
    st.subheader("Positional compatibility ranking")
    a, b = st.columns([3, 2])
    with a:
        chart(probability_chart(ranking))
    with b:
        alternatives = ranking[~ranking.recorded].head(3)
        best = alternatives.iloc[0]
        st.metric(
            "Highest-ranked alternative",
            POSITION_NAMES[best.position],
            f"{best.probability:.1%} model probability",
            delta_color="off",
        )
        st.dataframe(
            alternatives.assign(
                position=alternatives.position.map(POSITION_NAMES),
                probability=alternatives.probability.map(lambda x: f"{x:.1%}"),
            )[["position", "probability"]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{MODEL_NAMES[model_name]} · {bundle['probability_method']} probabilities. "
            "Alternative means a model class other than the recorded match position, even when its score is low. All seven class scores sum to 100%."
        )
    st.divider()
    explanation(data, observation, ranking, model_name)
    if st.checkbox("Compare with another player", key="enable_comparison"):
        compare_players(data, available, observation, model_name)
    with st.expander("All measured model inputs and provenance"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Statistic": [feature_label(f) for f in FEATURES],
                    "Observed value": [row[f] for f in FEATURES],
                }
            ),
            hide_index=True,
        )
        st.write(
            {
                "player_id": row[GROUP],
                "observation_id": row.observation_id,
                "source_file": row.source_file,
                "source_record_id": row.source_record_id,
            }
        )


def performance(data, selection):
    st.title("Model Performance")
    st.caption("RESEARCH RESULTS · Same held-out players for every reported model")
    reports = data["outputs"] / "reports/week10"
    split = json.loads((reports / "split_integrity.json").read_text(encoding="utf-8"))
    quality = json.loads((reports / "data_quality.json").read_text(encoding="utf-8"))
    cols = st.columns(4)
    for col, name, value in zip(
        cols,
        ["Eligible appearances", "Players", "Test appearances", "Player overlap"],
        [
            quality["eligible_rows"],
            quality["eligible_players"],
            split["test_rows"],
            split["player_overlap"],
        ],
    ):
        col.metric(name, value)
    st.warning(
        "This is same-match position classification on one tournament. The Week 9 holdout is reused for comparison; matches and teams are shared across partitions. External and temporal generalization remain untested."
    )
    metrics = read_report(data, "test_metrics.csv")
    fig = px.bar(
        metrics.assign(label=metrics.model.map(MODEL_NAMES)),
        x="label",
        y="macro_f1",
        color="variant",
        barmode="group",
        color_discrete_sequence=["#93A4B5", GREEN, BLUE],
        labels={"label": "", "macro_f1": "Held-out macro F1", "variant": "Model variant"},
    )
    fig.update_yaxes(range=[0, 1])
    chart(fig)
    st.dataframe(
        metrics[
            [
                "model",
                "variant",
                "app_selected",
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Accuracy is the fraction classified correctly. Macro precision, recall and F1 give each position equal weight; macro F1 helps expose poor performance on rare positions that overall accuracy can hide. Balanced accuracy is mean class recall."
    )
    model = st.selectbox("Evaluation model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    variant = st.selectbox(
        "Evaluation variant",
        ["baseline", "tuned_raw", "tuned_sigmoid"],
        index=1 if selection["models"][model]["probability_method"] == "raw" else 2,
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        matrix = pd.read_csv(reports / f"confusion_{model}_{variant}.csv", index_col=0)
        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Greens",
            labels={"x": "Predicted position", "y": "Observed position", "color": "Appearances"},
        )
        chart(fig)
    with b:
        st.subheader("Per-position results")
        per_class = read_report(data, "per_class_metrics.csv")
        st.dataframe(
            per_class[per_class.model.eq(model) & per_class.variant.eq(variant)][
                ["class", "precision", "recall", "f1", "support"]
            ],
            hide_index=True,
            width="stretch",
        )
    st.subheader("Probability reliability")
    st.dataframe(
        metrics[["model", "variant", "log_loss", "multiclass_brier", "top_label_ece"]],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Lower is better. Multiclass Brier sums squared errors across all classes (range 0–2). ECE measures confidence/accuracy differences across eight fixed bins and depends on binning. Neither establishes adaptation probabilities."
    )
    curves = read_report(data, "test_reliability.csv")
    reliability_class = st.selectbox(
        "Reliability view",
        ["top_label"] + data["manifest"]["classes"],
        format_func=lambda v: "Top-class confidence" if v == "top_label" else POSITION_NAMES[v],
    )
    subset = curves[curves.model.eq(model) & curves["class"].eq(reliability_class)]
    fig = px.line(
        subset,
        x="mean_probability",
        y="observed_fraction",
        color="variant",
        markers=True,
        hover_data=["count"],
        labels={
            "mean_probability": "Mean predicted probability",
            "observed_fraction": "Observed fraction",
        },
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ideal reference",
            line=dict(dash="dot", color="gray"),
        )
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    chart(fig)
    st.caption(
        "Sparse bins are noisy; hover to inspect sample counts. Calibration choice used training OOF log loss only. These are held-out diagnostics, not selection criteria."
    )
    with st.expander("Selected hyperparameters and training selection diagnostics"):
        st.json(selection)
        st.dataframe(read_report(data, "calibration_selection.csv"), hide_index=True)
    st.subheader("Global model features")
    importance = (
        read_report(data, "permutation_importance.csv")
        .sort_values("mean", ascending=False)
        .head(12)
    )
    importance["label"] = importance.feature.map(feature_label)
    fig = px.bar(
        importance,
        x="mean",
        y="label",
        orientation="h",
        error_x="std",
        color_discrete_sequence=[BLUE],
        labels={"mean": "Validation macro F1 decrease after permutation", "label": ""},
    )
    fig.update_yaxes(autorange="reversed")
    chart(fig)
    st.caption(
        "Random Forest: global permutation importance on grouped training-validation folds; error bars show variation across folds/repeats, not confidence intervals. Correlated predictors can share or hide importance. This is not an individual explanation."
    )
    with st.expander("Logistic Regression coefficients and other fitted feature statistics"):
        st.dataframe(read_report(data, "feature_effects.csv"), hide_index=True, width="stretch")
        st.caption(
            "Coefficients describe the fitted raw model. Local contributions also depend on transformed feature values; see Player Explorer."
        )
    st.subheader("Class distribution")
    st.dataframe(read_report(data, "class_distribution.csv"), hide_index=True, width="stretch")
    with st.expander("Players observed in multiple positions"):
        st.json(json.loads((reports / "multiposition_audit.json").read_text(encoding="utf-8")))
        multi = read_report(data, "multiposition_classification.csv")
        if multi.empty:
            st.info(
                "No held-out observations belong to players with multiple eligible match roles."
            )
        else:
            st.dataframe(multi, hide_index=True)
        st.caption(
            "Exploratory same-match classification for players with multiple eligible observed roles. There is no measured adaptation-success outcome or controlled before/after comparison."
        )


def about():
    st.title("About the Project")
    st.markdown("""
**Predicting Positional Adaptability in Football Using Player Performance Data**

This university prototype asks whether observed performance profiles resemble different football positions.
It uses real StatsBomb open event data from the men's 2022 World Cup. Wyscout and Transfermarkt
exist elsewhere in the repository, but their available labels, minutes and features do not support this model.

**How it works.** Select a player and one eligible match. Thirty reviewed per-90, passing and event-location
features enter the saved training-median imputer and classifier. Logistic Regression also uses training-fitted
standardization. Player-grouped cross-validation selects hyperparameters; a separate player holdout evaluates
them. Training-only comparisons select raw or sigmoid-calibrated probabilities.

**Three different kinds of evidence.** Class probabilities rank observed position categories.
Training-position distributions describe statistical similarity. Logistic Regression contributions explain
the underlying model score relative to a competing class. None is a causal explanation of football ability.

**Limits.** This is a small, imbalanced, single-tournament sample. Roles are simplified; full-backs and wing-backs,
and wingers and wide midfielders, share categories. Event positions omit off-ball movement. Team tactics,
opponents and the position actually played affect the measured features. Repeated matches are not independent.
Observed minutes include added time, and only eligible appearances appear here. Missing measurements are never
shown as genuine zeroes. Goalkeepers and unknown roles are outside the model.

**What it cannot conclude.** A class score is not the probability of successfully changing position.
The study has no validated adaptation-success labels, no causal intervention and no external tournament test.
Multi-position exposure alone does not validate adaptability. Future work needs broader competitions,
temporal evaluation, contextual features and independently defined outcomes after real position changes.

**Data source: StatsBomb.** [Open data and attribution](https://github.com/statsbomb/open-data).
Data retain their provider terms; the repository's MIT licence applies to project code.
""")
    logo = ROOT / "assets/statsbomb-logo.png"
    if logo.is_file():
        st.image(str(logo), width=210)


def main():
    st.set_page_config(
        page_title="Football Positional Adaptability Analyzer", page_icon="⚽", layout="wide"
    )
    st.markdown(
        """<style>
        .block-container {max-width: 1420px; padding-top: 2rem;}
        h1, h2, h3 {letter-spacing: -0.025em;}
        [data-testid="stMetric"] {background: #fff; border: 1px solid #dfe7ed;
          border-radius: 12px; padding: 16px;}
        [data-testid="stMetricValue"] {font-size: 1.55rem;}
        [data-testid="stSidebar"] {border-right: 1px solid #dfe7ed;}
        </style>""",
        unsafe_allow_html=True,
    )
    st.sidebar.title("⚽ Position Lab")
    st.sidebar.caption("Football Positional Adaptability Analyzer")
    page = st.sidebar.radio(
        "Navigate",
        ["Player Explorer", "Model Performance", "About the Project"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "WEEK 10 · UNIVERSITY RESEARCH\n\nReal observations. Reproducible models. Exploratory compatibility."
    )
    if st.sidebar.button("Reload local artifacts"):
        cached_artifacts.clear()
    if page == "About the Project":
        about()
        return
    outputs = Path(os.environ.get("FOOTBALL_OUTPUT_ROOT", ROOT / "outputs"))
    manifest_path = outputs / "reports/week10/artifact_manifest.json"
    try:
        stamp = manifest_path.stat().st_mtime_ns if manifest_path.is_file() else 0
        data = cached_artifacts(str(outputs), stamp)
        selection = json.loads(
            (outputs / "reports/week10/selection.json").read_text(encoding="utf-8")
        )
        if page == "Player Explorer":
            explorer(data, selection)
        else:
            performance(data, selection)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        st.error(f"The local research artifacts could not be used: {error}")
        st.code(
            "python -m pip install -r requirements-lock.txt\npython -m pip install -e . --no-deps\npython scripts/tune_models.py\nstreamlit run app.py",
            language="bash",
        )
        st.caption(
            "The tuning command needs the real cleaned data. See README for dataset preparation. The app never trains or substitutes example predictions."
        )


if __name__ == "__main__":
    main()
