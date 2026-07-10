"""
=============================================================
Walmart Sales Forecasting -- Holiday & Markdown Impact Analysis
Uses feature ablation: predict once with real features, once
with holiday/markdown features zeroed out. The difference is
the model's estimated "lift" attributable to those features.

LIMITATION (stated explicitly, not hidden): this is an
ablation-based estimate, not a rigorous causal-inference method
like a randomized experiment or synthetic control. It assumes
the model has learned a reasonably accurate relationship between
these features and sales -- a fair approximation, but not a
bulletproof causal claim.
=============================================================
"""

import pandas as pd
from xgboost import XGBRegressor

from forecast_model import FEATURE_COLS

MARKDOWN_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
ABLATE_COLS = ["IsHoliday"] + MARKDOWN_COLS


def estimate_holiday_markdown_lift(model: XGBRegressor, df: pd.DataFrame) -> pd.DataFrame:
    """Returns df with two extra columns:
      - predicted_sales:      the model's normal prediction
      - baseline_sales:       prediction with IsHoliday=0 and all markdowns=0
      - estimated_lift:       predicted_sales - baseline_sales
    """
    X_real = df[FEATURE_COLS].copy()
    X_baseline = X_real.copy()
    for col in ABLATE_COLS:
        X_baseline[col] = 0

    result = df.copy()
    result["predicted_sales"] = model.predict(X_real)
    result["baseline_sales"] = model.predict(X_baseline)
    result["estimated_lift"] = result["predicted_sales"] - result["baseline_sales"]
    return result


def lift_by_holiday_week(df_with_lift: pd.DataFrame) -> pd.DataFrame:
    """Aggregate estimated lift for holiday weeks only, grouped by date --
    useful for a 'which holiday drives the most lift' chart."""
    holiday_rows = df_with_lift[df_with_lift["IsHoliday"] == 1]
    summary = (
        holiday_rows.groupby("Date")
        .agg(total_lift=("estimated_lift", "sum"), avg_lift_per_row=("estimated_lift", "mean"))
        .reset_index()
        .sort_values("total_lift", ascending=False)
    )
    return summary


def lift_by_store(df_with_lift: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total estimated lift (from both holidays and markdowns) per store."""
    summary = (
        df_with_lift.groupby("Store")
        .agg(total_lift=("estimated_lift", "sum"), avg_weekly_sales=("Weekly_Sales", "mean"))
        .reset_index()
        .sort_values("total_lift", ascending=False)
    )
    return summary


if __name__ == "__main__":
    import joblib
    from data_prep import load_and_prepare_data
    from forecast_model import MODEL_PATH

    df = load_and_prepare_data()
    model = joblib.load(MODEL_PATH)

    df_with_lift = estimate_holiday_markdown_lift(model, df)

    print("Top holiday weeks by estimated total lift:")
    print(lift_by_holiday_week(df_with_lift).head(10))

    print("\nTop stores by estimated total lift:")
    print(lift_by_store(df_with_lift).head(10))
