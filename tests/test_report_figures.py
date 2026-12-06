"""Research-integrity checks for final-report calculations and local deliverables."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from positional_adaptability.core import ROOT, sha256
from positional_adaptability.dashboard.data import load_artifacts
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET
from positional_adaptability.visualization.report_data import (
    POSITION_ORDER,
    RADAR_FEATURES,
    profile_similarity,
    select_case,
    training_percentiles,
)
from positional_adaptability.visualization.report_figures import SPECS


def test_cosine_keeps_negative_values_and_rejects_undefined_profiles():
    profiles = pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]], index=["a", "b"])
    similarity = profile_similarity(profiles)
    np.testing.assert_allclose(similarity, [[1, -1], [-1, 1]])
    assert list(similarity.index) == ["a", "b"]
    for bad in [[[0, 0]], [[np.nan, 1]]]:
        with pytest.raises(ValueError, match="finite, nonzero"):
            profile_similarity(pd.DataFrame(bad))


def test_training_percentiles_have_tie_midranks_and_do_not_refit_to_query():
    reference = [0, 0, 2, 4]
    # Numerical boundary tests only; these arrays are not football observations.
    query = [-10, 0, 1, 2, 3, 4, 100, np.nan]
    actual = training_percentiles(reference, query)
    np.testing.assert_allclose(actual[:-1], [0, 25, 50, 62.5, 75, 87.5, 100])
    assert np.isnan(actual[-1])
    assert training_percentiles(reference, [2])[0] == actual[3]
    with pytest.raises(ValueError, match="No observed training"):
        training_percentiles([np.nan], [1])


@pytest.fixture(scope="module")
def real_artifacts():
    if (
        not (ROOT / "outputs/reports/week10/artifact_manifest.json").exists()
        or not (ROOT / "outputs/models/week10/observations.parquet").exists()
    ):
        pytest.skip("Real local data/models are intentionally absent in a clean public clone")
    return load_artifacts(ROOT / "outputs")


def test_case_rule_uses_real_holdout_and_is_order_independent(real_artifacts):
    test = real_artifacts["observations"].query("partition == 'test'").reset_index(drop=True)
    probabilities = {
        name: pd.DataFrame(
            bundle["predictor"].predict_proba(test[FEATURES]), columns=bundle["predictor"].classes_
        )
        for name, bundle in real_artifacts["models"].items()
    }
    chosen, alternative, audit = select_case(test, probabilities)
    order = np.arange(len(test))[::-1]
    reordered = {name: p.iloc[order].reset_index(drop=True) for name, p in probabilities.items()}
    again, alternative_again, _ = select_case(test.iloc[order].reset_index(drop=True), reordered)
    assert (chosen, alternative) == (again, alternative_again)
    row = test[test.observation_id.eq(chosen)].iloc[0]
    assert row.partition == "test" and row.minutes_played >= 60
    assert row[RADAR_FEATURES].notna().all() and row[TARGET] != alternative
    score = audit.loc[audit.observation_id.eq(chosen), "minimum_alternative_probability"].iloc[0]
    assert score == audit.loc[audit.qualifies, "minimum_alternative_probability"].max()
    train = real_artifacts["observations"].query("partition == 'train'")
    assert not set(train[GROUP]) & set(test[GROUP])


@pytest.fixture(scope="module")
def delivery():
    directory = ROOT / "outputs/report_figures"
    if not (directory / "figure_manifest.json").exists():
        pytest.skip("Run scripts/generate_report_figures.py for deliverable validation")
    return directory, json.loads((directory / "figure_manifest.json").read_text(encoding="utf-8"))


def test_delivery_metrics_recompute_from_row_level_predictions(delivery):
    directory, manifest = delivery
    tables = directory / "tables"
    predictions = pd.read_csv(tables / "holdout_predictions.csv")
    metrics = pd.read_csv(tables / "model_comparison.csv")
    distribution = pd.read_csv(tables / "position_distribution.csv")
    assert distribution.observations.sum() == 1359
    assert distribution.test_observations.sum() == 272
    assert manifest["validation"]["split"]["player_overlap"] == 0
    for row in metrics.itertuples():
        selected = predictions[
            predictions.model.eq(row.model) & predictions.purpose.eq(row.purpose)
        ]
        assert len(selected) == 272 and selected.observation_id.is_unique
        assert accuracy_score(selected.actual, selected.predicted) == pytest.approx(row.accuracy)
        assert f1_score(
            selected.actual, selected.predicted, labels=POSITION_ORDER, average="macro"
        ) == pytest.approx(row.macro_f1)
        np.testing.assert_allclose(
            selected[["probability_" + p for p in POSITION_ORDER]].sum(axis=1), 1
        )
        if row.purpose == "historical_evaluation":
            saved = pd.read_csv(tables / f"{row.model}_confusion_matrix.csv", index_col=0)
            calculated = confusion_matrix(
                selected.actual, selected.predicted, labels=POSITION_ORDER
            )
            np.testing.assert_array_equal(saved, calculated)
            assert list(saved.columns) == list(saved.index) == POSITION_ORDER
            normalized = pd.read_csv(
                tables / f"{row.model}_confusion_matrix_normalized.csv", index_col=0
            )
            np.testing.assert_allclose(
                normalized, calculated / calculated.sum(axis=1, keepdims=True)
            )
    importance = pd.read_csv(tables / "permutation_importance.csv")
    repeats = pd.read_csv(tables / "permutation_importance_repeats.csv")
    for row in importance.itertuples():
        values = repeats[
            repeats.model.eq(row.model) & repeats.feature.eq(row.feature)
        ].macro_f1_decrease
        assert len(values) == row.repeats >= 20
        assert values.mean() == pytest.approx(row.mean)
        assert values.std(ddof=0) == pytest.approx(row.std)


def test_exported_profiles_coefficients_and_case_use_fitted_training_data(delivery, real_artifacts):
    directory, manifest = delivery
    cohort = real_artifacts["observations"]
    train = cohort[cohort.partition.eq("train")]
    pipeline = real_artifacts["models"]["logistic_regression"]["pipeline"]
    z = pd.DataFrame(pipeline[:-1].transform(cohort[FEATURES]), columns=FEATURES)
    expected = (
        z.assign(position=cohort[TARGET])
        .groupby("position")[manifest["profile_features"]]
        .mean()
        .loc[POSITION_ORDER]
    )
    exported = pd.read_csv(directory / "tables/standardized_position_profiles.csv", index_col=0)
    np.testing.assert_allclose(exported, expected)
    coefficients = pd.read_csv(
        directory / "tables/logistic_regression_coefficients.csv", index_col=0
    )
    fitted = pipeline.named_steps["classifier"]
    np.testing.assert_allclose(coefficients.loc[fitted.classes_], fitted.coef_)
    row = cohort[cohort.observation_id.eq(manifest["player_case"]["observation_id"])].iloc[0]
    profiles = pd.read_csv(directory / "tables/player_case_profile.csv")
    for record in profiles.itertuples():
        values = (
            [row[record.feature]]
            if record.role == "player"
            else train.loc[train[TARGET].eq(record.position), record.feature]
        )
        expected = np.mean(training_percentiles(train[record.feature], values))
        assert record.training_percentile_mean == pytest.approx(expected)
    probabilities = pd.read_csv(directory / "tables/player_case_probabilities.csv")
    np.testing.assert_allclose(probabilities.groupby("model").probability.sum(), 1)


def test_images_manifest_and_zip_are_consistent(delivery):
    directory, manifest = delivery
    for relative, metadata in manifest["tables"].items():
        assert sha256(directory / relative) == metadata["sha256"]
    expected_members = {
        "report_figures/figure_manifest.json",
        "report_figures/report_figure_findings.md",
    }
    expected_members.update("report_figures/" + p for p in manifest["tables"])
    for entry in manifest["figures"]:
        if entry["status"] != "generated":
            continue
        name = entry["filename"].removesuffix(".png")
        with Image.open(directory / entry["filename"]) as image:
            assert image.size == tuple(round(v * 300) for v in SPECS[name])
            image.verify()
        assert (directory / entry["pdf_filename"]).read_bytes().startswith(b"%PDF-")
        assert entry["validation"]["all_artist_bounds_inside_canvas"]
        expected_members.update("report_figures/" + entry[k] for k in ["filename", "pdf_filename"])
    with zipfile.ZipFile(directory.parent / "report_figures.zip") as archive:
        assert set(archive.namelist()) == expected_members
        assert archive.testzip() is None
        for member in archive.namelist():
            assert (
                archive.read(member)
                == (directory / member.removeprefix("report_figures/")).read_bytes()
            )
