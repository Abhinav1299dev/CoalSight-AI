"""Hold-out evaluation with plots saved to reports/.

    python -m src.evaluate
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.pipeline import FEATURES, ROOT, TARGET, build_pipeline, load_dataset


def main() -> None:
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )
    pred = build_pipeline().fit(X_train, y_train).predict(X_test)

    print(f"MAE  : {mean_absolute_error(y_test, pred):.3f} MT")
    print(f"R²   : {r2_score(y_test, pred):.3f}")

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, alpha=0.6)
    lim = max(y_test.max(), pred.max()) * 1.05
    ax.plot([0.01, lim], [0.01, lim], "--", color="grey")
    ax.set(xscale="log", yscale="log", xlabel="Actual (MT)", ylabel="Predicted (MT)",
           title="Actual vs predicted production")
    fig.savefig(out / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log1p(y_test) - np.log1p(np.clip(pred, 0, None)), bins=30)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(title="Residuals (log1p scale)", xlabel="Error")
    fig.savefig(out / "residuals.png", dpi=150, bbox_inches="tight")
    print(f"Plots saved to {out}")


if __name__ == "__main__":
    main()
