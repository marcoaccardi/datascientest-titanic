# Titanic — Streamlit binary classification

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://datascientest-titanic-jskyvkxaser6zby2xp64z3.streamlit.app/)

**Live app:** <https://datascientest-titanic-jskyvkxaser6zby2xp64z3.streamlit.app/>

Interactive Streamlit app walking through a Titanic survival prediction project:
exploration → data viz → modelling.

## Stack

- Streamlit (multi-page, native `pages/` layout)
- pandas, numpy
- scikit-learn (RandomForest, SVC, LogisticRegression)
- matplotlib + seaborn
- Managed with `uv`

## Run locally

```bash
uv sync
uv run streamlit run streamlit_app.py
```

Open <http://localhost:8501>.

## Project layout

```
streamlit_app.py          # home page
pages/
  1_Exploration.py        # head/shape/describe + NA toggle
  2_DataVizualization.py  # 8 plots
  3_Modelling.py          # model picker + accuracy/confusion
utils.py                  # cached load_data, preprocess, load_model
train_models.py           # offline training script (writes models/*.joblib)
models/                   # serialized classifiers (joblib)
.streamlit/config.toml    # theme + telemetry opt-out
train.csv                 # Titanic dataset (Kaggle schema)
requirements.txt          # pinned deps for Streamlit Cloud
runtime.txt               # Python version pin for Streamlit Cloud
```

## Retrain models

The app loads pre-trained classifiers from `models/*.joblib` (no training
at runtime). To regenerate them after a data or hyperparameter change:

```bash
uv run python train_models.py
```

Outputs (with accuracies):
- `models/random_forest.joblib` (~2.3 MB)
- `models/svc.joblib` (~41 KB)
- `models/logistic_regression.joblib` (~1.3 KB)

Commit the updated artifacts so Streamlit Cloud picks them up on next push.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public).
2. Go to <https://share.streamlit.io>.
3. Sign in with GitHub → **New app**.
4. Pick repo → branch `main` → main file `streamlit_app.py`.
5. Deploy. App URL: `https://<your-app>.streamlit.app`.

## Data source

Titanic `train.csv` from
<https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv>
(Kaggle-compatible schema).
