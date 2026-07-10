"""
=============================================================
Walmart Sales Forecasting -- Inference Wrapper
Clean interface between the trained model and the Streamlit app.
Loads the saved model once, exposes simple functions for the
app to call without needing to know about feature engineering
details.
=============================================================
"""

import os
import joblib
import pandas as pd

from forecast_model import FEATURE_COLS, MODEL_PATH
from impact_analysis import estimate_holiday_markdown_lift

_model_cache = None


def get_model():
    """Load the trained model once and cache it (avoids reloading on every
    Streamlit rerun)."""
    global _model_cache
    if _model_cache is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. Run "
                f"`python src/forecast_model.py` first to train and save one."
            )
        _model_cache = joblib.load(MODEL_PATH)
    return _model_cache


def predict_for_store_dept(df: pd.DataFrame, store: int, dept: int) -> pd.DataFrame:
    """Return historical rows for a given store/dept, plus model predictions
    and estimated holiday/markdown lift for each row -- everything the app
    needs to plot in one call."""
    model = get_model()
    subset = df[(df["Store"] == store) & (df["Dept"] == dept)].sort_values("Date")

    if subset.empty:
        return subset

    return estimate_holiday_markdown_lift(model, subset)


def available_store_dept_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Distinct (Store, Dept) combinations available in the dataset --
    used to populate the app's dropdown selectors."""
    return df[["Store", "Dept"]].drop_duplicates().sort_values(["Store", "Dept"])
