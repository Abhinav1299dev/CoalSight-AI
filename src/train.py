"""Train the model, report cross-validated metrics and save both.

    python -m src.train
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

from src.pipeline import FEATURES, METRICS_PATH, MODEL_PATH, TARGET, build_pipeline, load_dataset


def main() -> dict:
    df = load_dataset()
    X, y = df[FEATURES], df[TARGET]

    cv = cross_validate(
        build_pipeline(),
        X,
        y,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring=("r2", "neg_mean_absolute_error"),
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "rows": int(len(df)),
        "cv_r2_mean": round(float(np.mean(cv["test_r2"])), 3),
        "cv_r2_std": round(float(np.std(cv["test_r2"])), 3),
        "cv_mae_mt": round(float(-np.mean(cv["test_neg_mean_absolute_error"])), 3),
        "holdout_r2": round(float(r2_score(y_test, pred)), 3),
        "holdout_r2_log": round(float(r2_score(np.log1p(y_test), np.log1p(np.clip(pred, 0, None)))), 3),
        "holdout_mae_mt": round(float(mean_absolute_error(y_test, pred)), 3),
        "baseline_mae_mt": round(float(mean_absolute_error(y_test, np.full(len(y_test), y_train.median()))), 3),
        "production_q50": round(float(y.quantile(0.5)), 3),
        "production_q75": round(float(y.quantile(0.75)), 3),
    }

    final = build_pipeline().fit(X, y)  # ship a model trained on all rows
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    main()
