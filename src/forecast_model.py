"""
=============================================================
Walmart Sales Forecasting -- Model Training & Evaluation
Trains an XGBoost regressor on the cleaned dataset, evaluates
with WMAE (the real Kaggle competition metric -- holiday weeks
are weighted 5x), and compares against a Prophet baseline.
=============================================================
"""

import os
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor

from data_prep import load_and_prepare_data

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "forecast_model.pkl")

FEATURE_COLS = [
    "Store", "Dept", "Type_Code", "Size", "IsHoliday",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "Year", "Month", "WeekOfYear",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
]
TARGET_COL = "Weekly_Sales"


def wmae(y_true: np.ndarray, y_pred: np.ndarray, is_holiday: np.ndarray) -> float:
    """Weighted Mean Absolute Error -- the official Kaggle metric for this
    competition. Holiday weeks are weighted 5x normal weeks, since getting
    those weeks right matters far more than average-week accuracy."""
    weights = np.where(is_holiday == 1, 5, 1)
    return float(np.sum(weights * np.abs(y_true - y_pred)) / np.sum(weights))


def time_based_split(df: pd.DataFrame, test_weeks: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically, NOT randomly -- random shuffling would leak
    future information into training for a time-series problem."""
    cutoff = df["Date"].max() - pd.Timedelta(weeks=test_weeks)
    train_df = df[df["Date"] <= cutoff]
    test_df = df[df["Date"] > cutoff]
    return train_df, test_df


def train_xgboost(train_df: pd.DataFrame) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])
    return model


def evaluate(model: XGBRegressor, test_df: pd.DataFrame) -> float:
    preds = model.predict(test_df[FEATURE_COLS])
    return wmae(test_df[TARGET_COL].values, preds, test_df["IsHoliday"].values)


def train_prophet_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> float:
    """A simple date-only baseline (total sales across all stores/depts,
    no external features) -- gives a fair comparison point for how much
    the extra features (markdowns, CPI, holiday, etc.) actually help."""
    from prophet import Prophet

    daily_train = (
        train_df.groupby("Date")[TARGET_COL].sum().reset_index()
        .rename(columns={"Date": "ds", TARGET_COL: "y"})
    )
    daily_test = (
        test_df.groupby("Date").agg({TARGET_COL: "sum", "IsHoliday": "max"}).reset_index()
        .rename(columns={"Date": "ds", TARGET_COL: "y"})
    )

    m = Prophet(weekly_seasonality=False, yearly_seasonality=True)
    m.fit(daily_train)

    forecast = m.predict(daily_test[["ds"]])
    preds = forecast["yhat"].values

    return wmae(daily_test["y"].values, preds, daily_test["IsHoliday"].values)


def save_model(model: XGBRegressor) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


def main():
    print("Loading cleaned data...")
    df = load_and_prepare_data()

    print("Splitting chronologically (last 12 weeks held out as test)...")
    train_df, test_df = time_based_split(df, test_weeks=12)
    print(f"  Train: {train_df.shape[0]:,} rows | Test: {test_df.shape[0]:,} rows")

    print("\nTraining XGBoost model...")
    model = train_xgboost(train_df)
    xgb_score = evaluate(model, test_df)
    print(f"  XGBoost WMAE: {xgb_score:,.2f}")

    print("\nTraining Prophet baseline (date-only, no external features)...")
    try:
        prophet_score = train_prophet_baseline(train_df, test_df)
        print(f"  Prophet WMAE (aggregate daily total): {prophet_score:,.2f}")
        print(
            f"\nNote: Prophet here forecasts total daily sales (not store/dept level), "
            f"so this is a directional comparison, not an apples-to-apples one -- "
            f"it illustrates how much the extra features help XGBoost at the granular level."
        )
    except ImportError:
        print("  Prophet not installed -- skipping baseline comparison.")

    print("\nSaving model...")
    save_model(model)
    print(f"  Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
