# CoalSight AI: Coal Mine Production Predictor

[![CI](https://github.com/Abhinav1299dev/CoalSight-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhinav1299dev/CoalSight-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Estimates a mine's annual coal or lignite output (million tonnes) from its state, operator, ownership, mine type and coordinates, using 459 Indian coal and lignite mines. A Streamlit app wraps the model for interactive predictions.

![CoalSight AI Streamlit app](screenshots/coal-analytics-dashboard.png)

## Results

5-fold cross-validation and a 20% hold-out set, reproducible with `python -m src.train`:

| Metric | Model | Median baseline |
|---|---|---|
| Hold-out MAE | **0.92 MT** | 1.30 MT |
| Hold-out R² | 0.39 | 0 |
| Hold-out R² on log scale | 0.47 | |
| Cross-validated R² | 0.27 ± 0.18 | |
| Cross-validated MAE | 1.32 MT | |

The model cuts the average error by **about 29%** against always predicting the median. R² is modest: location and operator explain only part of why one mine produces 0.01 MT and another 45 MT. Capacity, mine age and reserves are not in the public dataset, and those are what would move the score most.

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[load_dataset<br/>clean headers, values, ownership codes]
    B --> C[OneHotEncoder<br/>state, operator, ownership, mine type, resource]
    B --> D[latitude, longitude]
    C --> E[Random forest<br/>trained on log1p production]
    D --> E
    E --> F[expm1 → MT per year]
```

Choices worth noting:

- **One pipeline everywhere.** Training, evaluation, the CLI and the app all use `src/pipeline.py`, so the app cannot drift from what was trained.
- **Log target.** Output is heavily skewed (median 0.28 MT, max 45 MT), so the forest learns `log1p(production)`.
- **No mine name feature.** It is unique per row and would only memorise the training set.
- **Unknown categories are safe.** `handle_unknown="ignore"` means an unseen state or operator still gets a prediction.
- **Bands come from the data.** "Low / Medium / High" are the dataset's median and upper quartile, not fixed guesses.

## Run it

```bash
git clone https://github.com/Abhinav1299dev/CoalSight-AI.git
cd CoalSight-AI
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train          # trains, prints metrics, saves model/model.joblib
streamlit run app.py         # opens the app at http://localhost:8501
```

The app trains a model on first launch if `model/model.joblib` is missing, so `streamlit run app.py` works on its own.

Other commands:

```bash
python -m src.evaluate       # hold-out metrics and plots in reports/
python -m src.predict --state Jharkhand --owner CCL --mine-type OC --lat 23.7 --lon 85.6
python -m pytest -q          # 11 tests, including a headless run of the Streamlit app
```

## Project structure

```text
CoalSight-AI/
├── app.py                  Streamlit app
├── src/
│   ├── pipeline.py         Data cleaning + model pipeline (single source of truth)
│   ├── train.py            Cross-validation, hold-out metrics, saves model
│   ├── evaluate.py         Plots: actual vs predicted, residuals
│   └── predict.py          Command-line prediction
├── tests/                  Pipeline and app tests (pytest)
├── data/                   Coal mines and state reserves CSVs
└── .github/workflows/      CI: tests and training on every push
```

## Data

Public dataset of Indian coal and lignite mines: state, mine, operator, ownership (central government, state government, private), mine type (opencast, underground, mixed), coordinates and annual production.

## License

[MIT](LICENSE)
