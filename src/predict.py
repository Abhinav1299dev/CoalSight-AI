"""Predict one mine's production from the command line.

    python -m src.predict --state Jharkhand --resource Coal --ownership "Central Govt" \
        --mine-type OC --owner CCL --lat 23.7 --lon 85.6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.pipeline import MODEL_PATH, load_saved_model


def main(argv: list[str] | None = None, model_path: Path = MODEL_PATH) -> float:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True)
    p.add_argument("--resource", choices=["Coal", "Lignite"], default="Coal")
    p.add_argument("--ownership", choices=["Central Govt", "State Govt", "Private"], default="Central Govt")
    p.add_argument("--mine-type", choices=["OC", "UG", "Mixed"], default="OC")
    p.add_argument("--owner", default="")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    a = p.parse_args(argv)

    model = load_saved_model(model_path)
    if model is None:
        sys.exit(f"No usable trained model at {model_path}. Run `python -m src.train` first.")

    row = pd.DataFrame([{
        "state": a.state, "resource": a.resource, "ownership": a.ownership,
        "mine_type": a.mine_type, "owner": a.owner, "latitude": a.lat, "longitude": a.lon,
    }])
    prediction = float(model.predict(row)[0])
    print(f"Predicted production: {prediction:.3f} MT")
    return prediction


if __name__ == "__main__":
    main()
