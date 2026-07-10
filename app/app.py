"""
=============================================================
Walmart Sales Forecasting -- Streamlit App
Pick a store/department, see historical sales, model predictions,
and estimated holiday/markdown lift, all in one view.
=============================================================
"""

import os
import sys

# Allow importing from src/ regardless of where streamlit is launched from.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from data_prep import load_and_prepare_data
from predict import predict_for_store_dept, available_store_dept_pairs

st.set_page_config(page_title="Walmart Sales Intelligence", layout="wide")


@st.cache_data
def get_data():
    return load_and_prepare_data()


st.title("Walmart Sales Forecasting & Impact Analysis")
st.caption(
    "Pick a store and department to see historical weekly sales, the model's "
    "predictions, and the estimated sales lift attributable to holidays and markdowns."
)

try:
    df = get_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

pairs = available_store_dept_pairs(df)
stores = sorted(pairs["Store"].unique().tolist())

with st.sidebar:
    st.header("Selection")
    store = st.selectbox("Store", stores)
    depts_for_store = sorted(pairs[pairs["Store"] == store]["Dept"].unique().tolist())
    dept = st.selectbox("Department", depts_for_store)

result = predict_for_store_dept(df, store, dept)

if result.empty:
    st.warning("No data for this store/department combination.")
    st.stop()

# -- Historical sales + model prediction chart -----------------------------
st.subheader(f"Store {store}, Dept {dept} — Weekly Sales")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=result["Date"], y=result["Weekly_Sales"],
    mode="lines", name="Actual Sales", line=dict(color="#1f77b4"),
))
fig.add_trace(go.Scatter(
    x=result["Date"], y=result["predicted_sales"],
    mode="lines", name="Model Prediction", line=dict(color="#ff7f0e", dash="dash"),
))

holiday_weeks = result[result["IsHoliday"] == 1]
if not holiday_weeks.empty:
    fig.add_trace(go.Scatter(
        x=holiday_weeks["Date"], y=holiday_weeks["Weekly_Sales"],
        mode="markers", name="Holiday Week",
        marker=dict(color="red", size=9, symbol="star"),
    ))

fig.update_layout(xaxis_title="Date", yaxis_title="Weekly Sales ($)", hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# -- Holiday / markdown impact panel ---------------------------------------
st.subheader("Estimated Holiday & Markdown Impact")

col1, col2, col3 = st.columns(3)
total_lift = result["estimated_lift"].sum()
avg_holiday_lift = holiday_weeks["estimated_lift"].mean() if not holiday_weeks.empty else 0
pct_weeks_holiday = 100 * len(holiday_weeks) / len(result) if len(result) else 0

col1.metric("Total Estimated Lift", f"${total_lift:,.0f}")
col2.metric("Avg. Lift per Holiday Week", f"${avg_holiday_lift:,.0f}")
col3.metric("Holiday Weeks in Range", f"{pct_weeks_holiday:.1f}%")

lift_fig = go.Figure()
lift_fig.add_trace(go.Bar(
    x=result["Date"], y=result["estimated_lift"],
    marker_color=["red" if h == 1 else "lightgray" for h in result["IsHoliday"]],
    name="Estimated Lift",
))
lift_fig.update_layout(
    xaxis_title="Date", yaxis_title="Estimated Lift ($)",
    title="Estimated sales lift from holidays/markdowns, per week (red = holiday week)",
)
st.plotly_chart(lift_fig, use_container_width=True)

st.caption(
    "Note: lift is estimated via feature ablation (predicting with vs. without "
    "holiday/markdown features) — an approximation of impact based on what the "
    "model has learned, not a controlled causal experiment."
)

with st.expander("Raw data for this selection"):
    st.dataframe(result[[
        "Date", "Weekly_Sales", "predicted_sales", "IsHoliday",
        "estimated_lift", "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    ]])
