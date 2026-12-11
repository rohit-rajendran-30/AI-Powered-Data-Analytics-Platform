
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

st.title("🔮 Sales Forecasting")
st.caption("Predict future sales trends using Machine Learning.")

df = get_dataset()

if df is None:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

# --------------------------------------------------
# DATA VALIDATION AND PREPARATION
# --------------------------------------------------

if "Order Date" not in df.columns or "Sales" not in df.columns:
    st.error("Your dataset must contain Order Date and Sales columns.")
    st.stop()

df = df.copy()

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

df = df.dropna(subset=["Order Date", "Sales"])

if df.empty:
    st.error("No valid sales records found.")
    st.stop()

monthly_sales = (
    df.set_index("Order Date")
    .resample("ME")["Sales"]
    .sum()
    .reset_index()
    .sort_values("Order Date")
)

if len(monthly_sales) < 3:
    st.error("At least three months of sales data are required.")
    st.stop()

# --------------------------------------------------
# OVERVIEW METRICS
# --------------------------------------------------

st.subheader("📊 Sales Performance Overview")

total_sales = df["Sales"].sum()
average_monthly_sales = monthly_sales["Sales"].mean()
highest_month = monthly_sales.loc[
    monthly_sales["Sales"].idxmax()
]
lowest_month = monthly_sales.loc[
    monthly_sales["Sales"].idxmin()
]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Monthly Average", f"${average_monthly_sales:,.2f}")
col3.metric("Best Sales Month", f"${highest_month['Sales']:,.2f}")
col4.metric("Months Analyzed", f"{len(monthly_sales):,}")

st.divider()

# --------------------------------------------------
# HISTORICAL SALES TREND
# --------------------------------------------------

st.subheader("📈 Historical Monthly Sales")
st.caption("Explore your historical sales performance over time.")

historical_chart = px.area(
    monthly_sales,
    x="Order Date",
    y="Sales",
    title="Historical Monthly Sales Trend",
    template="plotly_dark",
    markers=True
)

historical_chart.update_traces(
    line_color="#8B5CF6",
    fillcolor="rgba(139,92,246,0.15)"
)

historical_chart.update_layout(
    height=430,
    title_x=0.02,
    hovermode="x unified"
)

st.plotly_chart(
    historical_chart,
    use_container_width=True
)

st.divider()

# --------------------------------------------------
# MACHINE LEARNING MODEL
# --------------------------------------------------

st.subheader("🤖 Machine Learning Sales Prediction")
st.caption("Generate future sales estimates using Linear Regression.")

monthly_sales["Month_Number"] = range(len(monthly_sales))

X = monthly_sales[["Month_Number"]]
y = monthly_sales["Sales"]

model = LinearRegression()
model.fit(X, y)

forecast_months = st.slider(
    "Select forecast period (months)",
    min_value=1,
    max_value=12,
    value=3
)

future_numbers = range(
    len(monthly_sales),
    len(monthly_sales) + forecast_months
)

future_df = pd.DataFrame({
    "Month_Number": list(future_numbers)
})

future_df["Predicted Sales"] = model.predict(
    future_df[["Month_Number"]]
)

future_df["Predicted Sales"] = (
    future_df["Predicted Sales"].clip(lower=0)
)

future_dates = pd.date_range(
    start=monthly_sales["Order Date"].max()
    + pd.offsets.MonthEnd(1),
    periods=forecast_months,
    freq="ME"
)

future_df["Order Date"] = future_dates

# --------------------------------------------------
# FORECAST RESULTS
# --------------------------------------------------

total_forecast = future_df["Predicted Sales"].sum()
average_forecast = future_df["Predicted Sales"].mean()

last_month_sales = monthly_sales["Sales"].iloc[-1]
first_forecast = future_df["Predicted Sales"].iloc[0]

forecast_change = (
    (first_forecast - last_month_sales) / last_month_sales * 100
    if last_month_sales != 0 else 0
)

st.markdown("#### 📌 Forecast Summary")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Forecast Sales",
    f"${total_forecast:,.2f}"
)

col2.metric(
    "Average Forecast Sales",
    f"${average_forecast:,.2f}"
)

col3.metric(
    "First Month Change",
    f"{forecast_change:+.2f}%",
    help="Compared with the most recent historical month."
)

st.divider()

# --------------------------------------------------
# HISTORICAL VS FORECAST CHART
# --------------------------------------------------

st.subheader("📊 Historical vs Predicted Sales")

historical_plot = monthly_sales[
    ["Order Date", "Sales"]
].copy()

historical_plot["Type"] = "Historical Sales"
historical_plot = historical_plot.rename(
    columns={"Sales": "Amount"}
)

forecast_plot = future_df[
    ["Order Date", "Predicted Sales"]
].copy()

forecast_plot["Type"] = "Predicted Sales"
forecast_plot = forecast_plot.rename(
    columns={"Predicted Sales": "Amount"}
)

combined_data = pd.concat(
    [historical_plot, forecast_plot],
    ignore_index=True
)

forecast_chart = px.line(
    combined_data,
    x="Order Date",
    y="Amount",
    color="Type",
    markers=True,
    title="Historical and Forecast Sales",
    template="plotly_dark",
    color_discrete_map={
        "Historical Sales": "#8B5CF6",
        "Predicted Sales": "#22C55E"
    }
)

forecast_chart.update_layout(
    height=450,
    title_x=0.02,
    hovermode="x unified"
)

st.plotly_chart(
    forecast_chart,
    use_container_width=True
)

st.divider()

# --------------------------------------------------
# FORECAST TABLE
# --------------------------------------------------

st.subheader("📋 Detailed Forecast Results")

display_forecast = future_df[
    ["Order Date", "Predicted Sales"]
].copy()

display_forecast["Order Date"] = (
    display_forecast["Order Date"].dt.strftime("%B %Y")
)

display_forecast["Predicted Sales"] = (
    display_forecast["Predicted Sales"].map(
        lambda value: f"${value:,.2f}"
    )
)

st.dataframe(
    display_forecast,
    use_container_width=True,
    hide_index=True
)

# Download forecast
csv_data = future_df[
    ["Order Date", "Predicted Sales"]
].to_csv(index=False)

st.download_button(
    label="📥 Download Forecast CSV",
    data=csv_data,
    file_name="sales_forecast.csv",
    mime="text/csv"
)

st.info(
    "Forecasting method: Linear Regression. "
    "These are estimates based on historical monthly sales, "
    "not guaranteed future results. This simple model does not "
    "account for seasonality or external business factors."
)

st.caption(
    "AI-Powered Data Analytics Platform · Sales Forecasting"
)
