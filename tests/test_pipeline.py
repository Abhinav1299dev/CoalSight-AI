import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    TARGET,
    build_pipeline,
    load_dataset,
    production_band,
)


@pytest.fixture(scope="module")
def df():
    return load_dataset()


def test_dataset_is_clean(df):
    assert len(df) > 400
    assert set(FEATURES + [TARGET]) <= set(df.columns)
    assert df[TARGET].ge(0).all()
    assert df[NUMERIC].notna().all().all()
    # Raw values had trailing spaces ("Jharkhand ") and ownership codes.
    assert not df["state"].str.endswith(" ").any()
    assert set(df["ownership"]) <= {"Central Govt", "State Govt", "Private"}


def test_mine_name_is_not_a_feature():
    assert "mine_name" not in FEATURES


@pytest.fixture(scope="module")
def model(df):
    return build_pipeline(n_estimators=50).fit(df[FEATURES], df[TARGET])


def test_predictions_are_finite_and_non_negative(model, df):
    pred = model.predict(df[FEATURES].head(25))
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


def test_coordinates_change_the_prediction(model, df):
    row = df[FEATURES].iloc[[0]].copy()
    moved = row.copy()
    moved[["latitude", "longitude"]] = [17.6, 80.5]
    assert model.predict(row)[0] != pytest.approx(model.predict(moved)[0])


def test_unseen_category_does_not_crash(model, df):
    row = df[FEATURES].iloc[[0]].copy()
    row["state"] = "Atlantis"
    row["owner"] = "Nobody Ltd"
    assert np.isfinite(model.predict(row)).all()


def test_beats_median_baseline_on_holdout(df):
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=0)
    pred = build_pipeline(n_estimators=100).fit(X_tr, y_tr).predict(X_te)
    baseline = mean_absolute_error(y_te, np.full(len(y_te), y_tr.median()))
    assert mean_absolute_error(y_te, pred) < baseline


@pytest.mark.parametrize("value,band", [(0.1, "Low"), (0.5, "Medium"), (5.0, "High")])
def test_production_band(value, band):
    assert production_band(value, q50=0.28, q75=1.2) == band


def test_categoricals_are_strings(df):
    for col in CATEGORICAL:
        assert pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object


def test_load_saved_model_round_trip(model, tmp_path):
    import joblib

    from src.pipeline import load_saved_model

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    assert load_saved_model(path) is not None
    assert load_saved_model(tmp_path / "missing.joblib") is None


def test_load_saved_model_rejects_unreadable_or_other_version_files(tmp_path, monkeypatch):
    import warnings

    from sklearn.exceptions import InconsistentVersionWarning

    from src import pipeline

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a pickle")
    assert pipeline.load_saved_model(corrupt) is None

    def load_from_other_version(path):
        warnings.warn(InconsistentVersionWarning(
            estimator_name="RandomForestRegressor",
            current_sklearn_version="1.5.0",
            original_sklearn_version="1.4.0",
        ))
        return object()

    monkeypatch.setattr(pipeline.joblib, "load", load_from_other_version)
    assert pipeline.load_saved_model(corrupt) is None
