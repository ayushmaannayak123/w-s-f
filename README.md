# Walmart Sales Forecasting & Impact Analysis

A sales forecasting system built on the Walmart Kaggle dataset that predicts
weekly sales, quantifies the estimated impact of holidays and markdowns, and
serves both through an interactive Streamlit app.

## What this does

1. **Forecasts** weekly sales per store/department using XGBoost, trained on
   historical sales plus external features (temperature, fuel price, CPI,
   unemployment, markdowns), evaluated with WMAE — the actual metric used in
   the original Kaggle competition (holiday weeks weighted 5x).
2. **Explains** how much of that forecast is attributable to holidays and
   markdowns specifically, using feature ablation (predicting with vs.
   without those features).
3. **Serves** both through a Streamlit app — pick a store/department, see
   historical sales, the model's forecast, and the estimated holiday/markdown
   lift, all in one view.

## Project structure

```
walmart-sales-forecasting/
├── data/                     # place train.csv, features.csv, stores.csv here
├── notebooks/
│   ├── 01_eda.ipynb          # exploratory analysis
│   └── 02_modeling.ipynb     # model experimentation
├── src/
│   ├── data_prep.py          # merge/clean/feature-engineer
│   ├── forecast_model.py     # train + evaluate XGBoost, Prophet baseline
│   ├── impact_analysis.py    # holiday/markdown lift via feature ablation
│   └── predict.py            # inference wrapper used by the app
├── app/
│   └── app.py                # Streamlit app
├── models/                   # trained model saved here after training
├── .streamlit/
│   └── config.toml           # app theming
├── requirements.txt
└── .gitignore
```

## Setup

```bash
git clone <your-repo-url>
cd walmart-sales-forecasting

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Get the data

1. Go to Kaggle and download **"Walmart Recruiting - Store Sales Forecasting"**
2. Place `train.csv`, `features.csv`, and `stores.csv` into the `data/` folder

## Run it — step by step

```bash
# 1. Build the cleaned, merged dataset (run once; cached after this)
python src/data_prep.py

# 2. Train the forecasting model — prints WMAE score, saves the model
python src/forecast_model.py

# 3. (optional) Explore holiday/markdown impact from the command line
python src/impact_analysis.py

# 4. Launch the app
streamlit run app/app.py
```

The app opens in your browser at `http://localhost:8501`. Pick a store and
department from the sidebar to see the forecast and impact analysis update.

## Notebooks

`notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb` are starter
notebooks for exploration — open them in VS Code (with the Jupyter
extension) or via `jupyter notebook`. They import from `src/`, so run them
with the notebook's working directory set to `notebooks/` (the default when
opened from the project root in VS Code).

## Model details

- **Algorithm:** XGBoost regressor on tabular features (store, department,
  type, size, holiday flag, temperature, fuel price, CPI, unemployment,
  markdowns, date-derived seasonality features)
- **Evaluation:** WMAE (Weighted Mean Absolute Error) — holiday weeks
  weighted 5x, matching the original Kaggle competition's scoring
- **Baseline comparison:** Prophet, trained on aggregate daily sales with no
  external features, to illustrate how much the extra features contribute
- **Train/test split:** chronological (last 12 weeks held out), not random —
  random shuffling would leak future information into training for a
  time-series problem

## Impact analysis methodology

Holiday/markdown impact is estimated via **feature ablation**: the model
predicts once with real feature values, and once with `IsHoliday` and all
`MarkDown` columns zeroed out. The difference between the two predictions is
the estimated "lift" attributable to those features.

**Limitation, stated plainly:** this is an ablation-based estimate, not a
rigorous causal-inference method like a randomized experiment or synthetic
control. It assumes the model has learned a reasonably accurate relationship
between these features and sales — a fair approximation, not a bulletproof
causal claim.

## Tech stack

- pandas, numpy — data processing
- XGBoost — primary forecasting model
- Prophet — baseline comparison
- scikit-learn — utilities
- Streamlit + Plotly — interactive app and charts
- joblib — model persistence