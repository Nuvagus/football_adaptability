"""Validated local artifacts and exact source/player/match selection."""

import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from positional_adaptability.core import sha256
from positional_adaptability.features.aggregate import KEY
from positional_adaptability.features.per90_features import MINUTES_BASES
from positional_adaptability.modeling.data import FEATURES, GROUP, TARGET, select_features
from positional_adaptability.modeling.probability import validate_probabilities
from positional_adaptability.processing.positions import taxonomy

POSITION_NAMES = {
    "CB": "Centre-back",
    "FB_WB": "Full-back / wing-back",
    "DM": "Defensive midfielder",
    "CM": "Central midfielder",
    "AM": "Attacking midfielder",
    "WINGER": "Winger / wide midfielder",
    "FORWARD": "Forward",
}
MODEL_NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


def build_observations(cohort, manifest, registry):
    """Use registry IDs for names, with a documented fallback when names are absent."""
    names = registry.rename(
        columns={"source_player_id": "player_id", "source_player_name": "registry_name"}
    )
    names = names[["source", "player_id", GROUP, "registry_name"]].drop_duplicates()
    if names.duplicated(["source", "player_id"]).any():
        raise ValueError("Conflicting identity registry entries")
    out = cohort.merge(
        names,
        on=["source", "player_id", GROUP],
        how="left",
        validate="many_to_one",
        indicator="registry_join",
    )
    if not out.registry_join.eq("both").all():
        raise ValueError("Player absent from identity registry")
    out["name_available"] = out.registry_name.notna() & out.registry_name.str.strip().ne("")
    out["display_name"] = out.registry_name.where(out.name_available, out[GROUP])
    out = out.merge(
        manifest[KEY + [GROUP, TARGET, "partition"]],
        on=KEY + [GROUP, TARGET],
        how="outer",
        validate="one_to_one",
        indicator="split_join",
    )
    if not out.split_join.eq("both").all():
        raise ValueError("Observation/split mapping mismatch")
    out["observation_id"] = out.source + ":" + out.match_id + ":" + out.player_id
    fields = (
        KEY
        + [
            GROUP,
            TARGET,
            "partition",
            "observation_id",
            "display_name",
            "name_available",
            "match_date",
            "team",
            "opponent",
            "competition",
            "season",
            "minutes_played",
            "minutes_basis",
            "dominant_position_share",
            "position_basis",
            "performance_coverage",
            "recorded_player_events",
            "is_generated",
            "source_file",
            "source_record_id",
        ]
        + FEATURES
    )
    out = out[fields].sort_values(KEY).reset_index(drop=True)
    validate_observations(out)
    return out


def validate_observations(frame):
    required = set(
        KEY
        + FEATURES
        + [
            GROUP,
            TARGET,
            "partition",
            "observation_id",
            "display_name",
            "minutes_played",
            "minutes_basis",
            "dominant_position_share",
            "position_basis",
            "performance_coverage",
            "recorded_player_events",
            "is_generated",
            "source_file",
            "source_record_id",
        ]
    )
    if missing := required - set(frame):
        raise ValueError(f"Incomplete player profiles: missing {sorted(missing)}")
    if frame.empty or frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Missing or duplicate player observations")
    expected_id = frame.source + ":" + frame.match_id + ":" + frame.player_id
    if (
        not frame.observation_id.eq(expected_id).all()
        or not frame[GROUP].eq(frame.source + ":" + frame.player_id).all()
    ):
        raise ValueError("Player/observation identity mismatch")
    if frame.display_name.isna().any() or frame.display_name.str.strip().eq("").any():
        raise ValueError("Missing player display name or identifier fallback")
    allowed = set(taxonomy()[0]["classes"]) - {"GK", "UNKNOWN"}
    if not frame[TARGET].isin(allowed).all():
        raise ValueError("Unsupported recorded position")
    valid = (
        frame.source.eq("statsbomb")
        & frame.is_generated.eq(False)
        & frame.minutes_basis.eq(MINUTES_BASES["statsbomb"])
        & frame.position_basis.eq("observed_match_interval")
        & frame.performance_coverage.eq("observed_provider_event_sample")
        & frame.minutes_played.between(30, 160)
        & frame.dominant_position_share.between(0.8, 1)
        & frame.recorded_player_events.gt(0)
        & frame.partition.isin(["train", "test"])
    )
    if not valid.all() or frame[["source_file", "source_record_id"]].isna().any().any():
        raise ValueError("Unverified or ineligible player profile")
    if frame.groupby(GROUP).partition.nunique().gt(1).any():
        raise ValueError("Player leakage across partitions")
    if select_features(frame).isna().all(axis=1).any():
        raise ValueError("Player profile has no measured features")


def player_options(observations):
    """A stable-ID selector disambiguates namesakes; counts cover eligible rows only."""
    return (
        observations.groupby(GROUP, sort=True)
        .agg(
            display_name=("display_name", "first"),
            matches=("match_id", "nunique"),
            minutes=("minutes_played", "sum"),
            source=("source", "first"),
            partition=("partition", "first"),
        )
        .reset_index()
        .sort_values(["display_name", GROUP])
    )


def get_observation(observations, player_id, observation_id):
    row = observations[
        observations[GROUP].eq(player_id) & observations.observation_id.eq(observation_id)
    ]
    if len(row) != 1:
        raise ValueError("No unique match observation belongs to the selected player")
    return row.copy()


def rank_positions(predictor, observation):
    if len(observation) != 1:
        raise ValueError("Select exactly one player-match observation")
    x = select_features(observation)
    if x.isna().all(axis=1).any():
        raise ValueError("No measured player features")
    if list(predictor.feature_names_in_) != FEATURES:
        raise ValueError("Model feature order does not match the reviewed inputs")
    classes = list(predictor.classes_)
    p = validate_probabilities(predictor.predict_proba(x), classes)[0]
    recorded = observation.iloc[0][TARGET]
    if recorded not in classes:
        raise ValueError("Recorded position is absent from the model")
    result = pd.DataFrame({"position": classes, "probability": p})
    result["recorded"] = result.position.eq(recorded)
    result = result.sort_values(["probability", "position"], ascending=[False, True]).reset_index(
        drop=True
    )
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def load_artifacts(outputs):
    """Load trusted local artifacts only, after checksums and version/schema checks.

    Joblib is executable pickle data: never accept uploads or download arbitrary
    model files. A checksum detects stale/corrupt output; it is not a signature.
    """
    outputs = Path(outputs).resolve()
    manifest_path = outputs / "reports/week10/artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Week 10 artifacts missing. Run: python scripts/tune_models.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("features") != FEATURES:
        raise ValueError("Incompatible Week 10 artifact schema; retrain the models")
    for package, version in manifest["packages"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(
                f"Artifact dependency mismatch for {package}; install requirements-lock.txt or retrain"
            )
    required = {"models/week10/observations.parquet", "models/week10/references.parquet"}
    required.update(f"models/week10/{name}.joblib" for name in MODEL_NAMES)
    if not required <= set(manifest["files"]):
        raise ValueError("Incomplete model artifact manifest")
    for relative, digest in manifest["files"].items():
        path = (outputs / relative).resolve()
        if not path.is_relative_to(outputs) or not path.is_file() or sha256(path) != digest:
            raise ValueError(
                f"Missing or changed artifact: {relative}. Rerun scripts/tune_models.py"
            )
    folder = outputs / "models/week10"
    observations = pd.read_parquet(folder / "observations.parquet")
    validate_observations(observations)
    bundles = {name: joblib.load(folder / f"{name}.joblib") for name in MODEL_NAMES}
    for bundle in bundles.values():
        for model in [bundle["pipeline"], bundle["predictor"]]:
            if (
                list(model.feature_names_in_) != FEATURES
                or list(model.classes_) != manifest["classes"]
            ):
                raise ValueError("Model schema/classes disagree with manifest")
    return {
        "observations": observations,
        "models": bundles,
        "manifest": manifest,
        "references": pd.read_parquet(folder / "references.parquet"),
        "outputs": outputs,
    }
