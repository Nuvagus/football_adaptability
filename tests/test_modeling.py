"""Isolated technical fixtures only; never add these to research observations."""

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from test_per90_analysis import fixture_frame, prepare

from positional_adaptability.core import load_config
from positional_adaptability.modeling.data import (
    FEATURES,
    GROUP,
    TARGET,
    build_dataset,
    feature_inventory,
    select_features,
    verify_observed_labels,
)
from positional_adaptability.modeling.evaluation import (
    calculate_metrics,
    evaluate_models,
    feature_effects,
)
from positional_adaptability.modeling.models import make_models
from positional_adaptability.modeling.splits import grouped_folds, make_splits, validate_partition
from positional_adaptability.week9 import load_inputs, run


@pytest.fixture
def technical_cohort():
    base = prepare(fixture_frame()).iloc[0].to_dict()
    rng = np.random.default_rng(17)
    rows = []
    for label in ["CB", "CM", "FORWARD"]:
        for player in range(15):
            pid = f"technical-{label}-{player}"
            for appearance in range(2):
                rows.append(
                    base
                    | {
                        "player_id": pid,
                        GROUP: "statsbomb:" + pid,
                        "match_id": f"technical-match-{appearance}",
                        TARGET: label,
                        "source_file": "technical-fixture",
                        "source_record_id": pid,
                    }
                    | dict(zip(FEATURES, rng.uniform(0.1, 5, len(FEATURES))))
                )
    return pd.DataFrame(rows)


@pytest.fixture
def model_config():
    cfg = copy.deepcopy(load_config("modeling"))
    cfg.update(holdout_folds=3, cv_folds=3, minimum_class_players=3)
    cfg["random_forest"]["n_estimators"] = 8
    return cfg


def test_feature_target_selection_and_full_inventory(technical_cohort, model_config):
    frame = technical_cohort.assign(secret_label=123, team_id=456, market_value=789)
    cohort, audit, quality = build_dataset(frame, load_config("pipeline"))
    x = select_features(cohort)
    assert list(x) == FEATURES
    assert not {TARGET, GROUP, "secret_label", "team_id", "market_value"} & set(x)
    assert audit.included.all() and quality["eligible_players"] == 45
    a, b, _, _, _ = make_splits(cohort, model_config)
    inventory = feature_inventory(frame, cohort, cohort.iloc[a], cohort.iloc[b])
    assert set(inventory.feature) == set(frame)
    assert inventory.selected.sum() == len(FEATURES)


@pytest.mark.parametrize(
    "field",
    [
        TARGET,
        GROUP,
        "position_group",
        "dominant_position_share",
        "team_id",
        "minutes_played",
        "eligible_for_model",
        "aerial_duels_per90",
    ],
)
def test_leakage_features_cannot_be_requested(technical_cohort, field):
    with pytest.raises(ValueError, match="allowlist"):
        select_features(technical_cohort.assign(**{field: 1}), ["shots_per90", field])


def test_missing_schema_numeric_and_invalid_origin_fail_closed(technical_cohort):
    with pytest.raises(ValueError, match="Missing required"):
        build_dataset(technical_cohort.drop(columns=FEATURES[0]), load_config("pipeline"))
    for value in [np.inf, -1]:
        with pytest.raises(ValueError, match="predictor"):
            select_features(technical_cohort.assign(shots_per90=value))
    with pytest.raises(ValueError, match="generated"):
        build_dataset(technical_cohort.assign(is_generated=True), load_config("pipeline"))
    with pytest.raises(ValueError, match="identity"):
        build_dataset(
            technical_cohort.assign(canonical_player_id="wrong:identity"), load_config("pipeline")
        )
    with pytest.raises(ValueError, match="provenance"):
        build_dataset(technical_cohort.assign(source_file=None), load_config("pipeline"))


@pytest.mark.parametrize(
    "change",
    [
        {"normalized_position": "UNKNOWN"},
        {"normalized_position": "GK"},
        {"position_basis": "profile_only"},
        {"minutes_played": 29},
        {"dominant_position_share": 0.79},
        {"performance_coverage": "no_attributable_player_events"},
        {"identity_in_registry": False},
        {"event_match_audited": False},
        {"recorded_player_events": 0},
        {"minutes_basis": "estimated"},
    ],
)
def test_invalid_observations_excluded_even_if_eligibility_flag_true(technical_cohort, change):
    frame = technical_cohort.copy()
    for key, value in change.items():
        frame.loc[0, key] = value
    cohort, audit, _ = build_dataset(frame, load_config("pipeline"))
    assert len(cohort) == len(frame) - 1
    assert not audit.included.all()
    assert audit.loc[~audit.included, "exclusion_reasons"].str.len().gt(0).all()


def test_duplicate_and_small_class_policy_is_explicit(technical_cohort):
    duplicate = pd.concat([technical_cohort, technical_cohort.iloc[:1]])
    cohort, _, quality = build_dataset(duplicate, load_config("pipeline"))
    assert len(cohort) == len(technical_cohort) and quality["exact_duplicates_removed"] == 1
    with pytest.raises(ValueError, match="conflicting"):
        build_dataset(
            pd.concat([technical_cohort, technical_cohort.iloc[:1].assign(shots_per90=999)]),
            load_config("pipeline"),
        )
    with pytest.raises(ValueError, match="Insufficient distinct players"):
        build_dataset(technical_cohort, load_config("pipeline"), minimum_class_players=16)


def test_group_integrity_reproducibility_and_input_order(technical_cohort, model_config):
    # Some players have multiple observed classes. Their appearances must stay together.
    technical_cohort.loc[1, TARGET] = "CM"
    a, _, _ = build_dataset(technical_cohort, load_config("pipeline"))
    b, _, _ = build_dataset(
        technical_cohort.sample(frac=1, random_state=4), load_config("pipeline")
    )
    first = make_splits(a, model_config)
    second = make_splits(b, model_config)
    pd.testing.assert_frame_equal(first[3], second[3])
    train, test, folds, manifest, audit = first
    assert not set(a.iloc[train][GROUP]) & set(a.iloc[test][GROUP])
    assert manifest.groupby(GROUP).partition.nunique().max() == 1
    assert (
        manifest.query("partition == 'train'").groupby(GROUP).cv_validation_fold.nunique().max()
        == 1
    )
    assert manifest.query("partition == 'test'").cv_validation_fold.isna().all()
    assert audit["player_overlap"] == 0
    training = a.iloc[train].reset_index(drop=True)
    for fit, valid in folds:
        assert not set(training.iloc[fit][GROUP]) & set(training.iloc[valid][GROUP])
    assert sorted(np.concatenate([valid for _, valid in folds]).tolist()) == list(
        range(len(training))
    )


def test_invalid_split_is_rejected(technical_cohort):
    with pytest.raises(ValueError, match="Player leakage"):
        validate_partition(technical_cohort, np.arange(0, 90, 2), np.arange(1, 90, 2))
    with pytest.raises(ValueError, match="Insufficient distinct players"):
        grouped_folds(technical_cohort, 16, 42)
    with pytest.raises(ValueError, match="lacks a class"):
        validate_partition(technical_cohort, np.arange(60), np.arange(60, 90))


def test_imputation_scaling_fit_on_training_only_and_source_unchanged(model_config):
    x = pd.DataFrame(
        {
            "shots_per90": [1.0, 3.0, np.nan, 5.0, 7.0, 9.0],
            "passes_per90": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    original = x.copy()
    y = pd.Series(["CB", "CM", "CB", "CM", "CB", "CM"])
    model = make_models(model_config)["logistic_regression"].fit(x, y)
    assert model.named_steps["imputer"].statistics_[0] == 5.0
    expected = x.fillna({"shots_per90": 5.0}).mean().to_numpy()
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, expected)
    model.predict(pd.DataFrame({"shots_per90": [np.nan, 100000.0], "passes_per90": [2, 100000]}))
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, expected)
    pd.testing.assert_frame_equal(x, original)


def test_all_missing_training_column_drops_without_test_value_leakage(model_config):
    x = pd.DataFrame({"shots_per90": [1, 2, 3, 4], "passes_per90": [np.nan] * 4})
    y = ["CB", "CM", "CB", "CM"]
    with pytest.warns(UserWarning, match="without any observed"):
        model = make_models(model_config)["logistic_regression"].fit(x, y)
    assert list(model.named_steps["imputer"].get_feature_names_out()) == ["shots_per90"]
    with pytest.warns(UserWarning, match="without any observed"):
        assert len(model.predict(x.fillna(9999))) == 4


def test_metrics_against_hand_calculation():
    metrics, per_class, matrix = calculate_metrics(
        ["CB", "CB", "CB", "CM"], ["CB"] * 4, ["CB", "CM"]
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == metrics["macro_recall"] == 0.5
    assert metrics["macro_precision"] == 0.375
    assert metrics["macro_f1"] == pytest.approx(3 / 7)
    assert per_class.support.tolist() == [3, 1]
    assert matrix.tolist() == [[3, 0], [1, 0]]
    with pytest.raises(ValueError, match="Unknown"):
        calculate_metrics(["CB"], ["UNKNOWN"], ["CB", "CM"])


def test_small_fixture_models_cv_persistence_and_reproducible_predictions(
    technical_cohort, model_config, tmp_path
):
    a, b, folds, _, _ = make_splits(technical_cohort, model_config)
    x = select_features(technical_cohort)
    y = technical_cohort[TARGET]
    train_x, train_y = x.iloc[a].reset_index(drop=True), y.iloc[a].reset_index(drop=True)
    result = evaluate_models(
        make_models(model_config), train_x, train_y, x.iloc[b], y.iloc[b], folds, sorted(y.unique())
    )
    assert len(result["cv"]) == 9
    assert result["metrics"].support.eq(len(b)).all()
    assert set(result["metrics"].partition) == {"test"}
    assert not feature_effects(result["fitted"]).empty
    for name, model in result["fitted"].items():
        repeat = clone(model).fit(train_x, train_y)
        np.testing.assert_allclose(model.predict_proba(x.iloc[b]), repeat.predict_proba(x.iloc[b]))
        path = tmp_path / f"{name}.joblib"
        joblib.dump(model, path)
        restored = joblib.load(path)
        np.testing.assert_array_equal(model.predict(x.iloc[b]), restored.predict(x.iloc[b]))
        assert result["confusion"][name].sum() == len(b)


def test_observed_position_verification_rejects_changed_label(technical_cohort):
    intervals = technical_cohort.copy()
    verify_observed_labels(technical_cohort, intervals)
    changed = technical_cohort.copy()
    changed.loc[0, TARGET] = "CM"
    with pytest.raises(ValueError, match="disagree"):
        verify_observed_labels(changed, intervals)


def test_missing_local_inputs_give_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="preprocess_data.py"):
        load_inputs(tmp_path)


def test_workflow_exports_on_isolated_fixture(tmp_path, technical_cohort, model_config):
    import yaml

    cfgdir = tmp_path / "config"
    cfgdir.mkdir()
    for name, value in [
        ("pipeline", load_config("pipeline")),
        ("positions", load_config("positions")),
        ("modeling", model_config),
    ]:
        (cfgdir / f"{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    base = tmp_path / "data/processed"
    (base / "research").mkdir(parents=True)
    (base / "statsbomb").mkdir()
    technical_cohort.to_parquet(base / "research/events_player_match_clean.parquet", index=False)
    technical_cohort.to_parquet(base / "research/player_match_positions.parquet", index=False)
    events = []
    for i, row in enumerate(technical_cohort.itertuples()):
        for period in [1, 2]:
            events.append(
                {
                    "source": "statsbomb",
                    "match_id": row.match_id,
                    "player_id": row.player_id,
                    "raw_event_id": f"technical-{i}-{period}",
                    "period": period,
                    "event_type": "Half End",
                    "raw_payload_json": "{}",
                }
            )
    pd.DataFrame(events).to_parquet(base / "statsbomb/events_normalized.parquet", index=False)
    # The inherited minimal technical fixture deliberately lacks many count totals.
    # Recalculation drops these all-missing fitting columns; it never fills source data.
    with pytest.warns(UserWarning, match="without any observed"):
        result = run(root=tmp_path)
    report = tmp_path / "outputs/reports/week9"
    assert (report / "technical_report.md").is_file()
    assert len(list((tmp_path / "outputs/models/week9").glob("*.joblib"))) == 3
    assert len(list((tmp_path / "outputs/figures/week9").glob("*.png"))) == 4
    assert result["metrics"].support.nunique() == 1
    assert len(pd.read_parquet(base / "research/week9/training_dataset.parquet")) == len(
        technical_cohort
    )
