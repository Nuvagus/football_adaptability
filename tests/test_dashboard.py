"""Small technical fixtures only; no fixture is written to research outputs."""

import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import test_modeling
import yaml
from sklearn.base import clone
from streamlit.testing.v1 import AppTest

from positional_adaptability.core import ROOT, load_config, sha256
from positional_adaptability.dashboard.data import (
    build_observations,
    get_observation,
    load_artifacts,
    player_options,
    rank_positions,
    validate_observations,
)
from positional_adaptability.dashboard.explanations import (
    compare_profile,
    descriptive_sentences,
    logistic_contributions,
    reference_statistics,
)
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET, select_features
from positional_adaptability.modeling.models import make_models
from positional_adaptability.modeling.probability import probability_metrics, validate_probabilities
from positional_adaptability.modeling.splits import make_splits
from positional_adaptability.week10 import run

model_config = test_modeling.model_config
technical_cohort = test_modeling.technical_cohort


def with_metadata(cohort):
    return cohort.assign(
        match_date="2020-01-01",
        team="Technical test team",
        opponent="Technical opponent",
        competition="Test only",
        season="2020",
    )


def registry_for(cohort):
    return (
        cohort[["source", "player_id", GROUP]]
        .drop_duplicates()
        .rename(columns={"player_id": "source_player_id"})
        .assign(source_player_name="Technical test player")
    )


@pytest.fixture
def observations(technical_cohort, model_config):
    cohort = with_metadata(technical_cohort)
    _, _, _, manifest, _ = make_splits(cohort, model_config)
    return build_observations(cohort, manifest, registry_for(cohort))


@pytest.fixture
def fitted(observations, model_config):
    train = observations.query("partition == 'train'")
    return make_models(model_config)["logistic_regression"].fit(
        select_features(train), train[TARGET]
    )


def test_namesakes_remain_separate_and_match_selection_checks_identity(observations):
    players = player_options(observations)
    assert len(players) == 45 and players.display_name.nunique() == 1
    assert players.matches.eq(2).all()
    row = observations.iloc[0]
    result = get_observation(observations, row[GROUP], row.observation_id)
    assert result.iloc[0][GROUP] == row[GROUP]
    with pytest.raises(ValueError, match="belongs"):
        get_observation(observations, "statsbomb:someone-else", row.observation_id)


def test_name_fallback_and_registry_integrity(technical_cohort, model_config):
    cohort = with_metadata(technical_cohort)
    _, _, _, manifest, _ = make_splits(cohort, model_config)
    registry = registry_for(cohort)
    registry.loc[registry.index[0], "source_player_name"] = None
    result = build_observations(cohort, manifest, registry)
    fallback = result[~result.name_available]
    assert len(fallback) == 2 and fallback.display_name.eq(fallback[GROUP]).all()
    with pytest.raises(ValueError, match="absent"):
        build_observations(cohort, manifest, registry.iloc[1:])
    with pytest.raises(ValueError, match="Conflicting"):
        build_observations(
            cohort,
            manifest,
            pd.concat([registry, registry.iloc[:1].assign(source_player_name="Conflict")]),
        )
    with pytest.raises(ValueError, match="mapping mismatch"):
        build_observations(cohort, manifest.iloc[1:], registry)


@pytest.mark.parametrize(
    "mutation",
    [
        "id",
        "duplicate",
        "missing_column",
        "all_missing",
        "invalid_minutes",
        "generated",
        "missing_provenance",
        "negative",
        "infinite",
        "unknown_position",
        "leaking_player",
    ],
)
def test_invalid_profiles_fail_closed(observations, mutation):
    frame = observations.copy()
    if mutation == "id":
        frame.loc[0, GROUP] = "wrong:player"
    elif mutation == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif mutation == "missing_column":
        frame = frame.drop(columns=FEATURES[0])
    elif mutation == "all_missing":
        frame.loc[0, FEATURES] = np.nan
    elif mutation == "invalid_minutes":
        frame.loc[0, "minutes_played"] = -1
    elif mutation == "generated":
        frame.loc[0, "is_generated"] = True
    elif mutation == "missing_provenance":
        frame.loc[0, "source_file"] = None
    elif mutation == "negative":
        frame.loc[0, FEATURES[0]] = -1
    elif mutation == "infinite":
        frame.loc[0, FEATURES[0]] = np.inf
    elif mutation == "unknown_position":
        frame.loc[0, TARGET] = "UNKNOWN"
    elif mutation == "leaking_player":
        frame.loc[0, "partition"] = "test" if frame.loc[0, "partition"] == "train" else "train"
    with pytest.raises(ValueError):
        validate_observations(frame)


def test_probabilities_ranking_and_missing_value_inference(observations, fitted):
    row = observations.iloc[:1].copy()
    row.loc[row.index[0], "pass_completion_pct"] = np.nan
    before = fitted.named_steps["imputer"].statistics_.copy()
    ranking = rank_positions(fitted, row)
    assert ranking.probability.sum() == pytest.approx(1)
    assert ranking.probability.is_monotonic_decreasing
    assert ranking.recorded.sum() == 1 and ranking[~ranking.recorded].position.nunique() == 2
    np.testing.assert_array_equal(before, fitted.named_steps["imputer"].statistics_)
    expected = dict(zip(fitted.classes_, fitted.predict_proba(select_features(row))[0]))
    assert ranking.set_index("position").probability.to_dict() == expected
    with pytest.raises(ValueError, match="exactly one"):
        rank_positions(fitted, observations.iloc[:2])
    with pytest.raises(ValueError, match="Missing required"):
        rank_positions(fitted, row.drop(columns=FEATURES[-1]))


@pytest.mark.parametrize(
    "values", [[[0.5, 0.6]], [[-0.1, 1.1]], [[np.nan, 1]], [[0.2, 0.3, 0.5]], []]
)
def test_invalid_probability_arrays_are_rejected(values):
    with pytest.raises(ValueError, match="probabilities"):
        validate_probabilities(values, ["CB", "CM"])


def test_probability_metrics_known_values_and_empty_bins():
    metrics, curves = probability_metrics(
        ["CB", "CM"], [[0.8, 0.2], [0.1, 0.9]], ["CB", "CM"], bins=4
    )
    assert metrics["multiclass_brier"] == pytest.approx(0.05)
    assert metrics["log_loss"] == pytest.approx(-np.log(0.8 * 0.9) / 2)
    assert metrics["top_label_ece"] == pytest.approx(0.15)
    assert curves["count"].gt(0).all()


def test_training_reference_statistics_missingness_and_self_exclusion(observations):
    train = observations.query("partition == 'train'").copy()
    reference = reference_statistics(train)
    row = reference.iloc[0]
    values = train.loc[train[TARGET].eq(row.position), row.feature]
    assert row["mean"] == pytest.approx(values.mean())
    assert row["median"] == pytest.approx(values.median())
    assert row["std"] == pytest.approx(values.std())
    assert row["p25"] == pytest.approx(values.quantile(0.25))
    with pytest.raises(ValueError, match="training"):
        reference_statistics(observations)
    player = train.iloc[:1].copy()
    position = player.iloc[0][TARGET]
    player.loc[player.index[0], "shots_per90"] = np.nan
    comparison = compare_profile(player, train, position)
    expected = train[train[TARGET].eq(position) & train[GROUP].ne(player.iloc[0][GROUP])]
    assert comparison.iloc[0]["count"] == len(expected)
    missing = comparison.set_index("feature").loc["shots_per90"]
    assert pd.isna(missing.player_value) and pd.isna(missing.percentile)


def test_descriptive_text_contains_calculated_values_and_handles_ties(observations):
    train = observations.query("partition == 'train'").copy()
    train["shots_per90"] = 2.0
    player = train.iloc[:1].copy()
    comparison = compare_profile(player, train, player.iloc[0][TARGET])
    row = comparison.set_index("feature").loc["shots_per90"]
    assert row.percentile == 50
    text = descriptive_sentences(comparison, ["shots_per90"])[0]
    assert "2.00, equal to the position median of 2.00" in text
    assert f"{int(row['count'])} appearances" in text
    assert "Small reference sample" in text
    assert not descriptive_sentences(comparison.assign(player_value=np.nan))


@pytest.mark.parametrize("binary", [False, True])
def test_linear_contributions_reconstruct_actual_log_probability_ratio(
    observations, fitted, binary
):
    if binary:
        subset = observations[observations[TARGET].isin(["CB", "CM"])]
        fitted = clone(fitted).fit(select_features(subset), subset[TARGET])
    row = observations.iloc[:1].copy()
    row.loc[row.index[0], FEATURES[0]] = np.nan
    a, b = fitted.classes_[:2]
    contributions, totals = logistic_contributions(fitted, row, a, b)
    probabilities = fitted.predict_proba(select_features(row))[0]
    assert totals["score_difference"] == pytest.approx(np.log(probabilities[0] / probabilities[1]))
    assert contributions.contribution.sum() + totals["intercept_difference"] == pytest.approx(
        totals["score_difference"]
    )
    assert contributions.set_index("feature").loc[FEATURES[0], "imputed"]
    with pytest.raises(ValueError, match="distinct"):
        logistic_contributions(fitted, row, a, a)


@pytest.fixture
def artifact_root(tmp_path, technical_cohort, model_config, monkeypatch):
    """Exercise the complete workflow on an isolated, named technical fixture."""
    cohort = with_metadata(technical_cohort)
    cfg = copy.deepcopy(load_config("tuning"))
    cfg.update(forest_candidates=1, calibration_folds=2, permutation_repeats=1)
    cfg["logistic_regression"] = {"classifier__C": [0.1, 1.0]}
    cfg["random_forest"] = {"classifier__n_estimators": [8], "classifier__max_depth": [3]}
    (tmp_path / "config").mkdir()
    for name, value in [
        ("modeling", model_config),
        ("tuning", cfg),
        ("pipeline", load_config("pipeline")),
    ]:
        (tmp_path / "config" / f"{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    registry_path = tmp_path / "data/processed/research/player_identity_map.parquet"
    registry_path.parent.mkdir(parents=True)
    registry_for(cohort).to_parquet(registry_path, index=False)
    monkeypatch.setattr(
        "positional_adaptability.week10.load_inputs", lambda root: (cohort, cohort.copy(), {})
    )
    run(root=tmp_path)
    return tmp_path / "outputs"


def test_offline_workflow_artifacts_metrics_and_calibration(artifact_root):
    data = load_artifacts(artifact_root)
    observations = data["observations"]
    test = observations.query("partition == 'test'")
    assert len(data["models"]) == 2 and len(data["references"]) == len(FEATURES) * 3
    metrics = pd.read_csv(artifact_root / "reports/week10/test_metrics.csv")
    assert len(metrics) == 6 and metrics.app_selected.sum() == 2
    assert metrics.support.eq(len(test)).all()
    for bundle in data["models"].values():
        p = bundle["predictor"].predict_proba(select_features(test))
        validate_probabilities(p, bundle["predictor"].classes_)
        assert rank_positions(
            bundle["predictor"], test.iloc[:1]
        ).probability.sum() == pytest.approx(1)
    for name in data["models"]:
        calibration = json.loads(
            (artifact_root / f"reports/week10/calibration_splits_{name}.json").read_text()
        )
        assert all(row["player_overlap"] == 0 for row in calibration)
    # Integrity is checked before executable joblib deserialization.
    path = artifact_root / "models/week10/logistic_regression.joblib"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed artifact"):
        load_artifacts(artifact_root)


def test_missing_artifacts_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="tune_models.py"):
        load_artifacts(tmp_path)


def test_schema_validation_after_artifact_hash_check(artifact_root):
    path = artifact_root / "models/week10/logistic_regression.joblib"
    bundle = joblib.load(path)
    bundle["pipeline"].named_steps["imputer"].feature_names_in_ = np.array(list(reversed(FEATURES)))
    joblib.dump(bundle, path)
    manifest_path = artifact_root / "reports/week10/artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["models/week10/logistic_regression.joblib"] = sha256(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema/classes"):
        load_artifacts(artifact_root)


def test_application_switches_models_players_positions_and_pages(artifact_root, monkeypatch):
    monkeypatch.setenv("FOOTBALL_OUTPUT_ROOT", str(artifact_root))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and not app.error and len(app.get("plotly_chart")) >= 2
    model = next(widget for widget in app.selectbox if widget.label == "Prediction model")
    model.set_value("logistic_regression").run()
    assert not app.exception and not app.error and len(app.get("plotly_chart")) == 3
    observations = load_artifacts(artifact_root)["observations"].query("partition == 'test'")
    player_id = player_options(observations).iloc[1][GROUP]
    app.selectbox(key="primary_player").set_value(player_id).run()
    match_id = observations[observations[GROUP].eq(player_id)].iloc[1].observation_id
    app.selectbox(key="primary_match").set_value(match_id).run()
    app.selectbox(key="explanation_position").set_value("CM").run()
    assert not app.exception and not app.error
    app.checkbox(key="enable_comparison").set_value(True).run()
    assert not app.exception and not app.error and len(app.get("plotly_chart")) == 4
    app.toggle[0].set_value(False).run()
    assert not app.exception and not app.error
    app.sidebar.radio[0].set_value("Model Performance").run()
    assert not app.exception and not app.error and len(app.get("plotly_chart")) == 4
    app.sidebar.radio[0].set_value("About the Project").run()
    assert not app.exception and not app.error


def test_application_missing_artifacts_still_has_about_page(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTBALL_OUTPUT_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and app.error and "tune_models.py" in app.error[0].value
    app.sidebar.radio[0].set_value("About the Project").run()
    assert not app.exception and not app.error
