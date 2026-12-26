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
w-s-f/
├── data/                     # cleaned dataset (raw Kaggle CSVs go here to retrain)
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
├── models/                   # trained XGBoost model
├── .streamlit/
│   └── config.toml           # app theming
├── requirements.txt
└── .gitignore
```

## Results

On the last 12 weeks of data (10 Aug to 26 Oct 2012, 35,563 store and department rows the
model never saw), the saved XGBoost model scores a **WMAE of about 2,802**. Average weekly
sales in that period are about 15,588 per department.

## Run it

The cleaned dataset and the trained model are included, so the app works straight after
installing.

```bash
git clone https://github.com/ayushmaannayak123/w-s-f.git
cd w-s-f

python -m venv venv
venv\Scripts\activate           # macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
streamlit run app/app.py
```

The app opens in your browser at `http://localhost:8501`. Pick a store and
department from the sidebar to see the forecast and impact analysis update.

## Retrain from the raw data (optional)

1. Download **"Walmart Recruiting - Store Sales Forecasting"** from Kaggle.
2. Put `train.csv`, `features.csv` and `stores.csv` into the `data/` folder and delete
   `data/cleaned_data.parquet`, otherwise the cached version is used.
3. Run the pipeline:

```bash
python src/data_prep.py         # merge and clean
python src/forecast_model.py    # train, print WMAE, save the model
python src/impact_analysis.py   # optional: holiday and markdown impact
```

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