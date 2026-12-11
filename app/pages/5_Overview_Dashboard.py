
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 Business Intelligence Dashboard")
st.caption(
    "Monitor sales, profit, customers and business performance."
)

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Upload a CSV or Excel file "
        "on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

# --------------------------------------------------
# DATA VALIDATION AND PREPARATION
# --------------------------------------------------

required_columns = ["Sales", "Profit"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

df = df.copy()

df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df["Profit"] = pd.to_numeric(df["Profit"], errors="coerce")

if "Order Date" in df.columns:
    df["Order Date"] = pd.to_datetime(
        df["Order Date"], errors="coerce"
    )

df = df.dropna(subset=["Sales", "Profit"])

if df.empty:
    st.error("No valid sales or profit records found.")
    st.stop()

# --------------------------------------------------
# INTERACTIVE FILTERS
# --------------------------------------------------

st.subheader("🎛️ Dashboard Filters")

filter_col1, filter_col2, filter_col3 = st.columns(3)

filtered_df = df.copy()

if "Region" in df.columns:
    regions = sorted(df["Region"].dropna().unique().tolist())

    with filter_col1:
        selected_regions = st.multiselect(
            "Select Region",
            regions,
            default=regions
        )

    filtered_df = filtered_df[
        filtered_df["Region"].isin(selected_regions)
    ]

if "Category" in df.columns:
    categories = sorted(
        df["Category"].dropna().unique().tolist()
    )

    with filter_col2:
        selected_categories = st.multiselect(
            "Select Category",
            categories,
            default=categories
        )

    filtered_df = filtered_df[
        filtered_df["Category"].isin(selected_categories)
    ]

if "Order Date" in df.columns:
    valid_dates = df["Order Date"].dropna()

    if not valid_dates.empty:
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        with filter_col3:
            date_range = st.date_input(
                "Select Order Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )

        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_date, end_date = date_range

            filtered_df = filtered_df[
                filtered_df["Order Date"].dt.date.between(
                    start_date, end_date
                )
            ]

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# --------------------------------------------------
# KPI CALCULATIONS
# --------------------------------------------------

total_sales = filtered_df["Sales"].sum()
total_profit = filtered_df["Profit"].sum()

total_orders = (
    filtered_df["Order ID"].nunique()
    if "Order ID" in filtered_df.columns
    else len(filtered_df)
)

total_customers = (
    filtered_df["Customer ID"].nunique()
    if "Customer ID" in filtered_df.columns
    else 0
)

profit_margin = (
    (total_profit / total_sales) * 100
    if total_sales != 0 else 0
)

average_order_value = (
    total_sales / total_orders
    if total_orders > 0 else 0
)

# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------

st.divider()
st.subheader("📌 Business Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Profit", f"${total_profit:,.2f}")
col3.metric("Total Orders", f"{total_orders:,}")
col4.metric("Total Customers", f"{total_customers:,}")

col5, col6 = st.columns(2)

col5.metric("Profit Margin", f"{profit_margin:.2f}%")
col6.metric("Average Order Value", f"${average_order_value:,.2f}")

# --------------------------------------------------
# SALES AND PROFIT BY CATEGORY
# --------------------------------------------------

st.divider()
st.subheader("🛒 Category Performance")

if "Category" in filtered_df.columns:

    category_data = (
        filtered_df.groupby("Category")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
        .reset_index()
    )

    chart1, chart2 = st.columns(2)

    with chart1:
        fig_category_sales = px.bar(
            category_data,
            x="Category",
            y="Sales",
            color="Category",
            text_auto=".2s",
            title="Sales by Category",
            template="plotly_dark"
        )

        fig_category_sales.update_layout(
            showlegend=False,
            xaxis_title="Category",
            yaxis_title="Sales ($)"
        )

        st.plotly_chart(
            fig_category_sales,
            use_container_width=True
        )

    with chart2:
        fig_category_profit = px.bar(
            category_data,
            x="Category",
            y="Profit",
            color="Profit",
            color_continuous_scale="Viridis",
            text_auto=".2s",
            title="Profit by Category",
            template="plotly_dark"
        )

        fig_category_profit.update_layout(
            xaxis_title="Category",
            yaxis_title="Profit ($)"
        )

        st.plotly_chart(
            fig_category_profit,
            use_container_width=True
        )

# --------------------------------------------------
# REGIONAL PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("🌍 Regional Performance")

if "Region" in filtered_df.columns:

    region_data = (
        filtered_df.groupby("Region")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
        .reset_index()
    )

    chart3, chart4 = st.columns(2)

    with chart3:
        fig_region = px.pie(
            region_data,
            names="Region",
            values="Sales",
            hole=0.55,
            title="Sales Distribution by Region",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig_region,
            use_container_width=True
        )

    with chart4:
        fig_region_profit = px.bar(
            region_data.sort_values("Profit", ascending=True),
            x="Profit",
            y="Region",
            orientation="h",
            color="Profit",
            color_continuous_scale="Viridis",
            title="Profit by Region",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig_region_profit,
            use_container_width=True
        )

# --------------------------------------------------
# MONTHLY SALES TREND
# --------------------------------------------------

st.divider()
st.subheader("📈 Sales and Profit Trends")

if "Order Date" in filtered_df.columns:

    trend_df = filtered_df.dropna(
        subset=["Order Date"]
    ).copy()

    if not trend_df.empty:

        monthly_data = (
            trend_df
            .set_index("Order Date")
            .resample("ME")
            .agg({
                "Sales": "sum",
                "Profit": "sum"
            })
            .reset_index()
        )

        fig_trend = px.line(
            monthly_data,
            x="Order Date",
            y=["Sales", "Profit"],
            markers=True,
            title="Monthly Sales and Profit Trend",
            template="plotly_dark"
        )

        fig_trend.update_layout(
            xaxis_title="Month",
            yaxis_title="Amount ($)",
            legend_title="Metric",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_trend,
            use_container_width=True
        )

# --------------------------------------------------
# BUSINESS INSIGHTS
# --------------------------------------------------

st.divider()
st.subheader("💡 Automated Business Insights")

insights = []

if "Category" in filtered_df.columns:
    category_performance = (
        filtered_df.groupby("Category")["Sales"].sum()
    )

    if not category_performance.empty:
        best_category = category_performance.idxmax()

        insights.append(
            f"🏆 **Top Sales Category:** {best_category} "
            f"with ${category_performance.max():,.2f} in sales."
        )

if "Region" in filtered_df.columns:
    region_performance = (
        filtered_df.groupby("Region")["Sales"].sum()
    )

    if not region_performance.empty:
        best_region = region_performance.idxmax()

        insights.append(
            f"🌍 **Top Region:** {best_region} "
            f"with ${region_performance.max():,.2f} in sales."
        )

if total_sales > 0:
    insights.append(
        f"💰 **Profit Margin:** {profit_margin:.2f}% "
        "of total sales."
    )

if "Order Date" in filtered_df.columns:
    monthly_insights = (
        filtered_df.dropna(subset=["Order Date"])
        .set_index("Order Date")
        .resample("ME")["Sales"]
        .sum()
    )

    if not monthly_insights.empty:
        best_month = monthly_insights.idxmax()

        insights.append(
            f"📅 **Best Sales Month:** {best_month.strftime('%B %Y')} "
            f"with ${monthly_insights.max():,.2f} in sales."
        )

for insight in insights:
    st.markdown(f"- {insight}")

# --------------------------------------------------
# DETAILED DATA
# --------------------------------------------------

st.divider()
st.subheader("📋 Filtered Transaction Details")

st.caption(
    f"Showing {len(filtered_df):,} records after applying filters."
)

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Filtered Dashboard Data",
    data=csv,
    file_name="business_dashboard_data.csv",
    mime="text/csv",
    use_container_width=True
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Business Intelligence Dashboard | Python · Streamlit · Plotly"
)
