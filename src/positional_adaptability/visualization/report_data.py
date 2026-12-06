"""Audited numerical inputs for report figures; never fit a predictive model here."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from positional_adaptability.core import load_config, sha256
from positional_adaptability.dashboard.data import build_observations, load_artifacts
from positional_adaptability.dashboard.explanations import logistic_contributions
from positional_adaptability.features.per90_features import PROFILE_METRICS
from positional_adaptability.modeling.data import (
    FEATURES,
    GROUP,
    TARGET,
    build_dataset,
    select_features,
    verify_observed_labels,
)
from positional_adaptability.modeling.evaluation import calculate_metrics
from positional_adaptability.modeling.probability import validate_probabilities
from positional_adaptability.modeling.splits import make_splits
from positional_adaptability.visualization.positional_analysis import POSITION_ORDER
from positional_adaptability.week9 import load_inputs

SEED = 42
BOX_FEATURES = ["shots_per90", "completed_passes_per90", "tackles_per90"]
RADAR_FEATURES = [
    "shots_per90",
    "completed_passes_per90",
    "successful_dribbles_per90",
    "tackles_per90",
    "interceptions_per90",
    "clearances_per90",
]
HISTORICAL = {
    "logistic_regression": {"accuracy": 0.7610, "macro_f1": 0.6562},
    "random_forest": {"accuracy": 0.8015, "macro_f1": 0.6869},
}
CASE_RULE = (
    "Among original holdout appearances with >=60 observed minutes, complete radar inputs, "
    "and the same highest-ranked alternative under both app-selected predictors, retain "
    "cases with alternative probability >=0.25 in both models. Choose the largest minimum "
    "of the two alternative probabilities; ties use ascending observation_id. "
    "Alternative-class ties use the unchanged taxonomy order. This deliberately selects "
    "a strong model/label disagreement, not a representative player or adaptation success."
)


def load_verified_experiment(root):
    """Reconcile source-derived eligibility, original splits and trusted fitted artifacts."""
    data = load_artifacts(root / "outputs")
    configuration = json.loads(
        (root / "outputs/reports/week10/configuration.json").read_text(encoding="utf-8")
    )
    inputs_match = {
        p: (root / p).is_file() and sha256(root / p) == digest
        for p, digest in configuration["input_sha256"].items()
    }
    if not all(inputs_match.values()):
        raise ValueError(f"Original training inputs changed: {inputs_match}")
    frame, intervals, _ = load_inputs(root)
    baseline = load_config("modeling", root)
    cohort, _, quality = build_dataset(
        frame, load_config("pipeline", root), baseline["minimum_class_players"]
    )
    verify_observed_labels(cohort, intervals)
    _, _, _, recovered_split, split_audit = make_splits(cohort, baseline)
    saved_split = pd.read_csv(
        root / "outputs/models/week10/split_manifest.csv",
        dtype={"match_id": str, "player_id": str},
    )
    pd.testing.assert_frame_equal(recovered_split, saved_split, check_dtype=False)
    registry = pd.read_parquet(root / "data/processed/research/player_identity_map.parquet")
    rebuilt = build_observations(cohort, recovered_split, registry)
    pd.testing.assert_frame_equal(rebuilt, data["observations"], check_dtype=False)
    week9_path = root / "data/processed/research/week9/split_manifest.csv"
    week9_match = None
    if week9_path.exists():
        week9_split = pd.read_csv(week9_path, dtype={"match_id": str, "player_id": str})
        pd.testing.assert_frame_equal(recovered_split, week9_split, check_dtype=False)
        week9_match = True
    selection = json.loads(
        (root / "outputs/reports/week10/selection.json").read_text(encoding="utf-8")
    )
    for name, bundle in data["models"].items():
        params = bundle["pipeline"].get_params()
        if any(params[k] != v for k, v in selection["models"][name]["parameters"].items()):
            raise ValueError(f"Saved {name} parameters differ from final selection")
        if bundle["probability_method"] != selection["models"][name]["probability_method"]:
            raise ValueError("Calibration selection disagrees with saved predictor")
    data.update(
        root=root,
        selection=selection,
        configuration=configuration,
        quality=quality,
        audit={
            "input_hashes_match_training": inputs_match,
            "source_rebuilt_observations_equal_saved": True,
            "observed_labels_verified_against_intervals": True,
            "recovered_split_equals_saved": True,
            "week9_split_equals_saved": week9_match,
            "split": split_audit,
            "historical_cohort_matches": len(cohort) == 1359 and cohort[GROUP].nunique() == 540,
        },
    )
    data["train"] = rebuilt[rebuilt.partition.eq("train")].reset_index(drop=True)
    data["test"] = rebuilt[rebuilt.partition.eq("test")].reset_index(drop=True)
    if set(rebuilt[TARGET]) != set(POSITION_ORDER):
        raise ValueError("Figure taxonomy differs from the original seven outfield classes")
    return data


def describe_cohort(data):
    """Shared training-fitted z scale, full-cohort summaries and training-fitted PCA."""
    cohort, train = data["observations"], data["train"]
    preprocessing = data["models"]["logistic_regression"]["pipeline"][:-1]
    names = list(preprocessing.get_feature_names_out())
    if names != FEATURES:
        raise ValueError("Unexpected fitted feature removal/order; review figure definitions")
    z = pd.DataFrame(preprocessing.transform(select_features(cohort)), columns=names)
    z_train = pd.DataFrame(preprocessing.transform(select_features(train)), columns=names)
    scaler = preprocessing.named_steps["scaler"]
    imputer = preprocessing.named_steps["imputer"]
    if not scaler.with_mean or not scaler.with_std:
        raise ValueError("Coefficient interpretation requires fitted unit-SD scaling")
    scaling = pd.DataFrame(
        {
            "feature": names,
            "training_median": imputer.statistics_,
            "training_mean_after_imputation": scaler.mean_,
            "training_population_sd_after_imputation": np.sqrt(scaler.var_),
            "scaler_divisor": scaler.scale_,
            "cohort_missing": cohort[names].isna().sum().to_numpy(),
            "training_missing": train[names].isna().sum().to_numpy(),
        }
    )
    profiles = z.assign(position=cohort[TARGET]).groupby("position")[PROFILE_METRICS].mean()
    profiles = profiles.reindex(POSITION_ORDER)
    similarity = profile_similarity(profiles)
    counts = (
        cohort.groupby(TARGET)
        .agg(
            observations=(GROUP, "size"),
            unique_players_nonadditive=(GROUP, "nunique"),
            observed_minutes=("minutes_played", "sum"),
        )
        .reindex(POSITION_ORDER)
    )
    counts.index.name = "position"
    for part in ["train", "test"]:
        counts[part + "_observations"] = data[part].groupby(TARGET).size()
    summary, extremes = [], []
    for feature in FEATURES:
        for position in POSITION_ORDER:
            group = cohort[cohort[TARGET].eq(position)]
            values = group[feature].dropna()
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            outside = group[feature].lt(lower) | group[feature].gt(upper)
            summary.append(
                dict(
                    position=position,
                    feature=feature,
                    n=len(values),
                    missing=group[feature].isna().sum(),
                    mean=values.mean(),
                    std=values.std(),
                    q1=q1,
                    median=median,
                    q3=q3,
                    minimum=values.min(),
                    maximum=values.max(),
                    tukey_outliers=int(outside.sum()),
                )
            )
            if feature in BOX_FEATURES:
                for row in group[outside].itertuples():
                    extremes.append(
                        dict(
                            observation_id=row.observation_id,
                            display_name=row.display_name,
                            position=position,
                            feature=feature,
                            value=getattr(row, feature),
                            minutes_played=row.minutes_played,
                            lower_fence=lower,
                            upper_fence=upper,
                        )
                    )
    pca = PCA(svd_solver="full").fit(z_train)
    scores = pd.DataFrame(pca.transform(z)[:, :2], columns=["PC1", "PC2"])
    scores.insert(0, "position", cohort[TARGET])
    scores.insert(0, "observation_id", cohort.observation_id)
    scores["partition"] = cohort.partition
    variance = pd.DataFrame(
        {
            "component": np.arange(1, len(names) + 1),
            "explained_variance": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_),
            "fit_partition": "train",
            "fit_observations": len(train),
        }
    )
    loadings = pd.DataFrame(
        pca.components_.T,
        index=pd.Index(names, name="feature"),
        columns=[f"PC{i + 1}" for i in range(len(names))],
    )
    overlap = []
    summary_df = pd.DataFrame(summary)
    for a, b in combinations(POSITION_ORDER, 2):
        sa = summary_df[summary_df.position.eq(a)].set_index("feature").loc[PROFILE_METRICS]
        sb = summary_df[summary_df.position.eq(b)].set_index("feature").loc[PROFILE_METRICS]
        overlap.append(
            dict(
                position_a=a,
                position_b=b,
                features=len(PROFILE_METRICS),
                overlapping_iqrs=int((np.maximum(sa.q1, sb.q1) <= np.minimum(sa.q3, sb.q3)).sum()),
                cosine_similarity=similarity.loc[a, b],
            )
        )
    data.update(
        z=z,
        profiles=profiles,
        similarity=similarity,
        counts=counts,
        distribution=summary_df,
        pca=pca,
        pca_scores=scores,
        pca_variance=variance,
        pca_loadings=loadings,
        scaling=scaling,
        extremes=pd.DataFrame(extremes),
        overlap=pd.DataFrame(overlap),
    )


def profile_similarity(profiles):
    values = profiles.to_numpy(float)
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0):
        raise ValueError("Cosine profiles require finite, nonzero vectors")
    return pd.DataFrame(cosine_similarity(values), index=profiles.index, columns=profiles.index)


def evaluate_saved_models(data, repeats):
    if repeats < 20:
        raise ValueError("Report importance requires at least 20 permutations")
    test, root = data["test"], data["root"]
    x, y = select_features(test), test[TARGET]
    comparison, reports, permutations, repeat_values, predictions = [], [], [], [], []
    confusion, app_probabilities = {}, {}
    original_metrics = pd.read_csv(root / "outputs/reports/week10/test_metrics.csv")
    for name, bundle in data["models"].items():
        for purpose, estimator, variant in [
            ("historical_evaluation", bundle["pipeline"], "tuned_raw"),
            ("application", bundle["predictor"], "tuned_" + bundle["probability_method"]),
        ]:
            classes = list(estimator.classes_)
            probabilities = validate_probabilities(estimator.predict_proba(x), classes)
            prediction = estimator.predict(x)
            metrics, report, matrix = calculate_metrics(y, prediction, POSITION_ORDER)
            saved = pd.read_csv(
                root / f"outputs/models/week10/test_predictions_{name}_{variant}.csv"
            )
            if not (
                np.array_equal(saved.observation_id, test.observation_id)
                and np.array_equal(saved.observed, y)
                and np.array_equal(saved.predicted, prediction)
                and np.allclose(
                    saved[["probability_" + c for c in classes]], probabilities, rtol=0, atol=1e-12
                )
            ):
                raise ValueError(
                    f"Reloaded {name}/{variant} differs from original row-level predictions"
                )
            original = original_metrics[
                original_metrics.model.eq(name) & original_metrics.variant.eq(variant)
            ].iloc[0]
            if not np.allclose(
                [metrics[m] for m in metrics],
                original[list(metrics)].to_numpy(float),
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError("Recalculated metrics differ from original evaluation")
            row = dict(model=name, purpose=purpose, variant=variant, observations=len(y), **metrics)
            if purpose == "historical_evaluation":
                for metric, historical in HISTORICAL[name].items():
                    row["reported_" + metric] = historical
                    row[metric + "_difference_from_rounded_report"] = metrics[metric] - historical
                    row[metric + "_matches_reported_rounding"] = (
                        round(metrics[metric], 4) == historical
                    )
                confusion[name] = matrix
                reports.append(
                    report.rename(columns={"class": "position", "f1": "f1_score"}).assign(
                        model=name, variant=variant
                    )
                )
                for average, weights in [("macro", None), ("weighted", report.support)]:
                    reports.append(
                        pd.DataFrame(
                            [
                                dict(
                                    position=average + "_average",
                                    model=name,
                                    variant=variant,
                                    support=report.support.sum(),
                                    precision=np.average(report.precision, weights=weights),
                                    recall=np.average(report.recall, weights=weights),
                                    f1_score=np.average(report.f1, weights=weights),
                                )
                            ]
                        )
                    )
            else:
                app_probabilities[name] = pd.DataFrame(probabilities, columns=classes)[
                    POSITION_ORDER
                ]
            comparison.append(row)
            pred = pd.DataFrame(probabilities, columns=["probability_" + c for c in classes])
            pred = pred.assign(
                observation_id=test.observation_id,
                actual=y,
                predicted=prediction,
                model=name,
                variant=variant,
                purpose=purpose,
            )
            predictions.append(pred)
        print(f"Holdout permutation importance: {name}, {repeats} repeats...", flush=True)
        with threadpool_limits(limits=1):
            importance = permutation_importance(
                bundle["pipeline"],
                x,
                y,
                scoring="f1_macro",
                n_repeats=repeats,
                random_state=SEED,
                n_jobs=1,
            )
        for j, feature in enumerate(FEATURES):
            permutations.append(
                dict(
                    model=name,
                    feature=feature,
                    mean=importance.importances_mean[j],
                    std=importance.importances_std[j],
                    repeats=repeats,
                    scoring="f1_macro",
                    partition="original_test",
                    variant="tuned_raw",
                )
            )
            repeat_values.extend(
                dict(model=name, feature=feature, repeat=k, macro_f1_decrease=value)
                for k, value in enumerate(importance.importances[j])
            )
    pipeline = data["models"]["logistic_regression"]["pipeline"]
    fitted = pipeline.named_steps["classifier"]
    names = list(pipeline[:-1].get_feature_names_out())
    coefficients = pd.DataFrame(
        fitted.coef_, index=pd.Index(fitted.classes_, name="position"), columns=names
    ).reindex(POSITION_ORDER)
    shown = (
        coefficients.abs().max().sort_values(ascending=False, kind="stable").head(12).index.tolist()
    )
    data.update(
        comparison=pd.DataFrame(comparison),
        classification=pd.concat(reports, ignore_index=True),
        confusion=confusion,
        importance=pd.DataFrame(permutations),
        importance_repeats=pd.DataFrame(repeat_values),
        predictions=pd.concat(predictions, ignore_index=True),
        app_probabilities=app_probabilities,
        coefficients=coefficients,
        coefficient_features=shown,
        intercepts=pd.DataFrame({"position": fitted.classes_, "intercept": fitted.intercept_}),
    )
    data["audit"]["saved_predictions_and_metrics_match"] = True
    data["audit"]["confusion_totals"] = {name: int(m.sum()) for name, m in confusion.items()}
    data["audit"]["all_probability_rows_sum_to_one"] = True


def select_case(test, probabilities):
    """A deterministic rule over all holdout cases, with every candidate exported."""
    candidates = test[["observation_id", "display_name", TARGET, "minutes_played"]].copy()
    for name, p in probabilities.items():
        values = p[POSITION_ORDER].to_numpy().copy()
        for i, position in enumerate(test[TARGET]):
            values[i, POSITION_ORDER.index(position)] = -1
        best = values.argmax(axis=1)
        candidates[name + "_alternative"] = np.asarray(POSITION_ORDER)[best]
        candidates[name + "_probability"] = values[np.arange(len(values)), best]
    candidates["complete_radar"] = test[RADAR_FEATURES].notna().all(axis=1)
    candidates["agreed_alternative"] = candidates.logistic_regression_alternative.eq(
        candidates.random_forest_alternative
    )
    candidates["minimum_alternative_probability"] = candidates[
        [n + "_probability" for n in probabilities]
    ].min(axis=1)
    candidates["qualifies"] = (
        candidates.minutes_played.ge(60)
        & candidates.complete_radar
        & candidates.agreed_alternative
        & candidates.minimum_alternative_probability.ge(0.25)
    )
    ranked = candidates[candidates.qualifies].sort_values(
        ["minimum_alternative_probability", "observation_id"],
        ascending=[False, True],
        kind="stable",
    )
    if ranked.empty:
        raise ValueError("No case satisfies the documented selection rule; no silent relaxation")
    chosen = ranked.iloc[0]
    return chosen.observation_id, chosen.random_forest_alternative, candidates


def training_percentiles(training_values, values):
    """Empirical midrank percentile, fit/reference values from training only."""
    ref = np.sort(np.asarray(training_values, float))
    ref = ref[np.isfinite(ref)]
    if not len(ref):
        raise ValueError("No observed training reference for percentile scale")
    values = np.asarray(values, float)
    result = (
        50
        * (np.searchsorted(ref, values, side="left") + np.searchsorted(ref, values, side="right"))
        / len(ref)
    )
    return np.where(np.isfinite(values), result, np.nan)


def build_case(data):
    train, test = data["train"], data["test"]
    observation_id, alternative, candidates = select_case(test, data["app_probabilities"])
    case = test[test.observation_id.eq(observation_id)]
    player, rows = case.iloc[0], []
    for feature in RADAR_FEATURES:
        ref = train[feature].dropna()
        for role, position in [
            ("player", player[TARGET]),
            ("recorded_reference", player[TARGET]),
            ("alternative_reference", alternative),
        ]:
            values = (
                case[feature]
                if role == "player"
                else train.loc[train[TARGET].eq(position), feature]
            )
            rows.append(
                dict(
                    role=role,
                    position=position,
                    feature=feature,
                    observed_count=values.notna().sum(),
                    raw_mean=values.mean(),
                    training_percentile_mean=np.nanmean(training_percentiles(ref, values)),
                )
            )
    case_probs = []
    for name, bundle in data["models"].items():
        p = data["app_probabilities"][name].loc[case.index[0]]
        ranks = p.rank(method="min", ascending=False)
        for position in POSITION_ORDER:
            case_probs.append(
                dict(
                    model=name,
                    variant="tuned_" + bundle["probability_method"],
                    position=position,
                    probability=p[position],
                    rank=int(ranks[position]),
                    recorded=position == player[TARGET],
                    alternative=position == alternative,
                )
            )
    contributions, totals = logistic_contributions(
        data["models"]["logistic_regression"]["pipeline"], case, alternative, player[TARGET]
    )
    data.update(
        case=player,
        alternative=alternative,
        case_profile=pd.DataFrame(rows),
        case_probabilities=pd.DataFrame(case_probs),
        case_candidates=candidates,
        case_contributions=contributions,
        case_logit=totals,
    )


def export_tables(data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    position_config = load_config("positions", data["root"])
    pd.DataFrame(
        [
            {
                "original_label": label,
                "normalized_position": position,
                "in_model": position in POSITION_ORDER,
            }
            for position, labels in position_config["labels"].items()
            for label in labels
        ]
    ).to_csv(directory / "original_position_mapping.csv", index=False)
    indexed = {
        "position_distribution": "counts",
        "standardized_position_profiles": "profiles",
        "position_similarity_matrix": "similarity",
        "pca_loadings": "pca_loadings",
        "logistic_regression_coefficients": "coefficients",
    }
    flat = {
        "feature_distribution_summary": "distribution",
        "pca_explained_variance": "pca_variance",
        "pca_scores": "pca_scores",
        "standardization_reference": "scaling",
        "feature_extreme_observations": "extremes",
        "position_profile_overlap": "overlap",
        "classification_metrics": "classification",
        "model_comparison": "comparison",
        "permutation_importance": "importance",
        "permutation_importance_repeats": "importance_repeats",
        "holdout_predictions": "predictions",
        "logistic_regression_intercepts": "intercepts",
        "player_case_profile": "case_profile",
        "player_case_probabilities": "case_probabilities",
        "player_case_selection_audit": "case_candidates",
        "player_case_logit_contributions": "case_contributions",
    }
    for filename, key in indexed.items():
        data[key].to_csv(directory / f"{filename}.csv", float_format="%.12g")
    for filename, key in flat.items():
        data[key].to_csv(directory / f"{filename}.csv", index=False, float_format="%.12g")
    for name, matrix in data["confusion"].items():
        pd.DataFrame(
            matrix, index=pd.Index(POSITION_ORDER, name="actual"), columns=POSITION_ORDER
        ).to_csv(directory / f"{name}_confusion_matrix.csv")
        pd.DataFrame(
            matrix / matrix.sum(axis=1, keepdims=True),
            index=pd.Index(POSITION_ORDER, name="actual"),
            columns=POSITION_ORDER,
        ).to_csv(directory / f"{name}_confusion_matrix_normalized.csv", float_format="%.12g")
