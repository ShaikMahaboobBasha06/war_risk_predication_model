# Conflict Risk Model

Predicts a country's conflict-risk category — **Low/Inactive, Turbulent, High, or
Extreme** (ACLED's own labels) — from its recent military spending behaviour.

Built on two public datasets:
- **[SIPRI Military Expenditure Database](https://www.sipri.org/databases/milex)** — country-level military spending, 1949–2025.
- **[ACLED Conflict Index](https://acleddata.com/conflict-index/)** — a 12-month rolling snapshot of each country's deadliness, danger, diffusion, and fragmentation.

## ⚠️ What this model is (and isn't)

This is an educational / portfolio project, **not** an operational forecasting
tool. It predicts a *relative risk category*, not a war's start date or which
specific countries will fight — that requires event-level, dyadic conflict
data (e.g. UCDP/PRIO, ACLED's raw event export) that this project doesn't use.

Model performance: ~0.42 cross-validated balanced accuracy across 4 classes,
and a 0.49 Spearman rank correlation against ACLED's own actual ranking —
real signal, but far from a crystal ball. High military spending signals
militarization, not necessarily active conflict.

## Project structure

```
conflict-risk-model/
├── app.py                     # Streamlit app (entry point for deployment)
├── requirements.txt
├── data/
│   ├── raw/                   # Source SIPRI + ACLED workbooks
│   ├── merged_dataset.csv     # Generated: merged features + labels
│   └── predictions.csv        # Generated: model predictions per country
├── model/
│   └── conflict_risk_model.joblib   # Generated: trained pipeline
├── src/
│   ├── data_loader.py         # Load & clean SIPRI/ACLED workbooks
│   ├── feature_engineering.py # Turn spending history into model features
│   └── train_model.py         # Train, evaluate, and save the model
└── .streamlit/config.toml     # App theme
```

## Run locally

```bash
git clone <your-repo-url>
cd conflict-risk-model
pip install -r requirements.txt

# (Optional) retrain the model from scratch — model/ and data/*.csv are
# already generated and committed, so this step isn't required to run the app.
python -m src.train_model

# Launch the app
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

**Important:** use **Python 3.11** (Python 3.12 is the fallback). Do not deploy this project
with Python 3.14, because the pinned ML stack can force older packages such as Pillow/pandas
into source builds on Community Cloud.

1. Push this folder to your GitHub repository.
2. In Streamlit Community Cloud, delete the old failed deployment if it is already using Python 3.14.
3. Create a new app from the repository and branch.
4. Set **Main file path** to `app.py`.
5. Open **Advanced settings** and select **Python 3.11**.
6. Deploy.

The repository already contains the trained model and generated predictions, so **do not retrain
during deployment**. Streamlit only needs to install `requirements.txt`, start `app.py`, and load
`model/conflict_risk_model.joblib` and `data/predictions.csv`.

### Expected repository structure

```text
conflict-risk-model/
├── app.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   └── train_model.py
├── model/
│   └── conflict_risk_model.joblib
└── data/
    ├── predictions.csv
    ├── merged_dataset.csv
    └── raw/
        ├── war2.xlsx
        └── ACLED_Conflict_Index_2025.xlsx
```

## Pushing this to GitHub

```bash
cd conflict-risk-model
git init
git add .
git commit -m "Initial commit: conflict risk model + Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## Retraining with new data

Drop updated SIPRI/ACLED workbooks into `data/raw/` (keep the same filenames,
or update the paths in `src/train_model.py`), then run:

```bash
python -m src.train_model
```

This regenerates `model/conflict_risk_model.joblib`, `data/merged_dataset.csv`,
and `data/predictions.csv` — commit and push those to redeploy the updated app.

## License / data attribution

SIPRI and ACLED data are used under their respective terms of use — attribute
both sources if you publish results derived from this project.
