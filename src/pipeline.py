"""Data loading and the model pipeline shared by training, evaluation and the app."""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Coal Mines Dataset india.csv"
MODEL_PATH = ROOT / "model" / "model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

TARGET = "production_mt"
CATEGORICAL = ["state", "resource", "ownership", "mine_type", "owner"]
NUMERIC = ["latitude", "longitude"]
FEATURES = CATEGORICAL + NUMERIC

RENAME = {
    "State/UT Name": "state",
    "Mine Name": "mine_name",
    "Coal/ Lignite Production": TARGET,
    "Coal Mine Owner Name": "owner",
    "Coal/Lignite": "resource",
    "Govt Owned/Private": "ownership",
    "TypeofMine": "mine_type",
    "Latitude": "latitude",
    "Longitude": "longitude",
}

OWNERSHIP_LABELS = {"G": "Central Govt", "SG": "State Govt", "P": "Private"}

log = logging.getLogger(__name__)


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and return clean, typed columns.

    The raw file has a BOM, trailing spaces in headers and values, and
    ownership codes (G/SG/P); all of that is normalised here, once.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.rename(columns=RENAME)

    for col in ["state", "mine_name", "owner", "resource", "ownership", "mine_type"]:
        df[col] = df[col].astype(str).str.strip()
    df["ownership"] = df["ownership"].map(OWNERSHIP_LABELS).fillna(df["ownership"])

    for col in [TARGET, *NUMERIC]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=[TARGET, *NUMERIC]).reset_index(drop=True)


def build_pipeline(n_estimators: int = 400, random_state: int = 42) -> TransformedTargetRegressor:
    """One-hot categoricals + raw coordinates into a random forest.

    Production is heavily right-skewed (median 0.28 MT, max 45 MT), so the
    forest is trained on log1p(production) and predictions are mapped back.
    Mine name is deliberately not a feature: it is unique per row and would
    only memorise the training set.
    """
    features = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    return TransformedTargetRegressor(
        regressor=Pipeline([("features", features), ("forest", forest)]),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def load_saved_model(path: Path | str = MODEL_PATH) -> TransformedTargetRegressor | None:
    """Load the model saved by ``src.train``, or return None if it cannot be used.

    A model pickled by a different scikit-learn version may fail to load or,
    worse, load and behave differently, so a version mismatch is treated the
    same as a missing file and the caller retrains.
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return joblib.load(path)
    except Exception as exc:
        log.warning("Ignoring saved model %s (%s); retrain with `python -m src.train`.", path, exc)
        return None


def production_band(value: float, q50: float, q75: float) -> str:
    """Label a prediction relative to the dataset's own distribution."""
    if value < q50:
        return "Low"
    if value < q75:
        return "Medium"
    return "High"
