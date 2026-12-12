
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from google import genai

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 Business Analytics")
st.caption(
    "Explore business performance, forecast sales, "
    "segment customers and generate AI-powered recommendations."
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
# SHARED DATA PREPARATION
# --------------------------------------------------

df = df.copy()

if "Sales" in df.columns:
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

if "Profit" in df.columns:
    df["Profit"] = pd.to_numeric(df["Profit"], errors="coerce")

if "Quantity" in df.columns:
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")

if "Order Date" in df.columns:
    df["Order Date"] = pd.to_datetime(
        df["Order Date"], errors="coerce"
    )

# --------------------------------------------------
# ANALYTICS TABS
# --------------------------------------------------

dashboard_tab, forecast_tab, segmentation_tab, recommendations_tab = st.tabs([
    "📊 Business Dashboard",
    "🔮 Sales Forecasting",
    "👥 Customer Segmentation",
    "🤖 AI Recommendations"
])

# ==================================================
# TAB 1: BUSINESS DASHBOARD
# ==================================================

with dashboard_tab:

    st.subheader("Business Performance Dashboard")
    st.caption("Monitor sales, profit, customers and business performance.")

    required_columns = ["Sales", "Profit"]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")

    else:
        dashboard_df = df.dropna(
            subset=["Sales", "Profit"]
        ).copy()

        if dashboard_df.empty:
            st.error("No valid sales or profit records found.")

        else:
            st.markdown("#### 🎛️ Dashboard Filters")

            filter_col1, filter_col2, filter_col3 = st.columns(3)

            filtered_df = dashboard_df.copy()

            if "Region" in dashboard_df.columns:
                regions = sorted(
                    dashboard_df["Region"].dropna().unique().tolist()
                )

                with filter_col1:
                    selected_regions = st.multiselect(
                        "Select Region",
                        regions,
                        default=regions,
                        key="ba_dashboard_regions"
                    )

                filtered_df = filtered_df[
                    filtered_df["Region"].isin(selected_regions)
                ]

            if "Category" in dashboard_df.columns:
                categories = sorted(
                    dashboard_df["Category"].dropna().unique().tolist()
                )

                with filter_col2:
                    selected_categories = st.multiselect(
                        "Select Category",
                        categories,
                        default=categories,
                        key="ba_dashboard_categories"
                    )

                filtered_df = filtered_df[
                    filtered_df["Category"].isin(selected_categories)
                ]

            if "Order Date" in dashboard_df.columns:
                valid_dates = dashboard_df["Order Date"].dropna()

                if not valid_dates.empty:
                    min_date = valid_dates.min().date()
                    max_date = valid_dates.max().date()

                    with filter_col3:
                        date_range = st.date_input(
                            "Select Order Date Range",
                            value=(min_date, max_date),
                            min_value=min_date,
                            max_value=max_date,
                            key="ba_dashboard_dates"
                        )

                    if (
                        isinstance(date_range, (tuple, list))
                        and len(date_range) == 2
                    ):
                        start_date, end_date = date_range

                        filtered_df = filtered_df[
                            filtered_df["Order Date"].dt.date.between(
                                start_date, end_date
                            )
                        ]

            if filtered_df.empty:
                st.warning("No records match the selected filters.")

            else:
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
                    total_profit / total_sales * 100
                    if total_sales != 0 else 0
                )

                average_order_value = (
                    total_sales / total_orders
                    if total_orders > 0 else 0
                )

                st.divider()
                st.markdown("#### 📌 Business Performance")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Total Sales", f"${total_sales:,.2f}")
                col2.metric("Total Profit", f"${total_profit:,.2f}")
                col3.metric("Total Orders", f"{total_orders:,}")
                col4.metric("Total Customers", f"{total_customers:,}")

                col5, col6 = st.columns(2)

                col5.metric("Profit Margin", f"{profit_margin:.2f}%")
                col6.metric(
                    "Average Order Value",
                    f"${average_order_value:,.2f}"
                )

                # Category performance
                if "Category" in filtered_df.columns:
                    st.divider()
                    st.markdown("#### 🛒 Category Performance")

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
                        fig = px.bar(
                            category_data,
                            x="Category",
                            y="Sales",
                            color="Category",
                            text_auto=".2s",
                            title="Sales by Category",
                            template="plotly_dark"
                        )
                        fig.update_layout(showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)

                    with chart2:
                        fig = px.bar(
                            category_data,
                            x="Category",
                            y="Profit",
                            color="Profit",
                            color_continuous_scale="Viridis",
                            text_auto=".2s",
                            title="Profit by Category",
                            template="plotly_dark"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                # Regional performance
                if "Region" in filtered_df.columns:
                    st.divider()
                    st.markdown("#### 🌍 Regional Performance")

                    region_data = (
                        filtered_df.groupby("Region")
                        .agg(
                            Sales=("Sales", "sum"),
                            Profit=("Profit", "sum")
                        )
                        .reset_index()
                    )

                    chart1, chart2 = st.columns(2)

                    with chart1:
                        fig = px.pie(
                            region_data,
                            names="Region",
                            values="Sales",
                            hole=0.55,
                            title="Sales Distribution by Region",
                            template="plotly_dark"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    with chart2:
                        fig = px.bar(
                            region_data.sort_values("Profit"),
                            x="Profit",
                            y="Region",
                            orientation="h",
                            color="Profit",
                            color_continuous_scale="Viridis",
                            title="Profit by Region",
                            template="plotly_dark"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                # Monthly trends
                if "Order Date" in filtered_df.columns:
                    trend_df = filtered_df.dropna(
                        subset=["Order Date"]
                    ).copy()

                    if not trend_df.empty:
                        st.divider()
                        st.markdown("#### 📈 Sales and Profit Trends")

                        monthly_data = (
                            trend_df.set_index("Order Date")
                            .resample("ME")
                            .agg({
                                "Sales": "sum",
                                "Profit": "sum"
                            })
                            .reset_index()
                        )

                        fig = px.line(
                            monthly_data,
                            x="Order Date",
                            y=["Sales", "Profit"],
                            markers=True,
                            title="Monthly Sales and Profit Trend",
                            template="plotly_dark"
                        )

                        fig.update_layout(hovermode="x unified")
                        st.plotly_chart(fig, use_container_width=True)

                # Automated insights
                st.divider()
                st.markdown("#### 💡 Automated Business Insights")

                insights = []

                if "Category" in filtered_df.columns:
                    category_sales = (
                        filtered_df.groupby("Category")["Sales"].sum()
                    )

                    if not category_sales.empty:
                        best_category = category_sales.idxmax()
                        insights.append(
                            f"🏆 **Top Sales Category:** {best_category} "
                            f"with ${category_sales.max():,.2f} in sales."
                        )

                if "Region" in filtered_df.columns:
                    region_sales = (
                        filtered_df.groupby("Region")["Sales"].sum()
                    )

                    if not region_sales.empty:
                        best_region = region_sales.idxmax()
                        insights.append(
                            f"🌍 **Top Region:** {best_region} "
                            f"with ${region_sales.max():,.2f} in sales."
                        )

                insights.append(
                    f"💰 **Profit Margin:** {profit_margin:.2f}%."
                )

                if "Order Date" in filtered_df.columns:
                    monthly_sales = (
                        filtered_df.dropna(subset=["Order Date"])
                        .set_index("Order Date")
                        .resample("ME")["Sales"]
                        .sum()
                    )

                    if not monthly_sales.empty:
                        best_month = monthly_sales.idxmax()
                        insights.append(
                            f"📅 **Best Sales Month:** "
                            f"{best_month.strftime('%B %Y')} "
                            f"with ${monthly_sales.max():,.2f} in sales."
                        )

                for insight in insights:
                    st.markdown(f"- {insight}")

                # Transaction details
                st.divider()
                st.markdown("#### 📋 Filtered Transaction Details")

                st.caption(
                    f"Showing {len(filtered_df):,} records after filtering."
                )

                st.dataframe(
                    filtered_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ Download Filtered Dashboard Data",
                    data=filtered_df.to_csv(index=False).encode("utf-8"),
                    file_name="business_dashboard_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="ba_dashboard_download"
                )


# ==================================================
# TAB 2: SALES FORECASTING
# ==================================================

with forecast_tab:

    st.subheader("🔮 Sales Forecasting")
    st.caption(
        "Predict future sales trends using Linear Regression."
    )

    if "Order Date" not in df.columns or "Sales" not in df.columns:
        st.error(
            "Your dataset must contain Order Date and Sales columns."
        )

    else:
        forecast_df = df.dropna(
            subset=["Order Date", "Sales"]
        ).copy()

        monthly_sales = (
            forecast_df.set_index("Order Date")
            .resample("ME")["Sales"]
            .sum()
            .reset_index()
            .sort_values("Order Date")
        )

        if len(monthly_sales) < 3:
            st.error(
                "At least three months of sales data are required."
            )

        else:
            st.markdown("#### 📊 Sales Performance Overview")

            highest_month = monthly_sales.loc[
                monthly_sales["Sales"].idxmax()
            ]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Sales",
                f"${forecast_df['Sales'].sum():,.2f}"
            )
            col2.metric(
                "Monthly Average",
                f"${monthly_sales['Sales'].mean():,.2f}"
            )
            col3.metric(
                "Best Sales Month",
                f"${highest_month['Sales']:,.2f}"
            )
            col4.metric(
                "Months Analyzed",
                f"{len(monthly_sales):,}"
            )

            st.divider()
            st.markdown("#### 📈 Historical Monthly Sales")

            historical_chart = px.area(
                monthly_sales,
                x="Order Date",
                y="Sales",
                title="Historical Monthly Sales Trend",
                template="plotly_dark",
                markers=True
            )

            historical_chart.update_layout(
                height=430,
                hovermode="x unified"
            )

            st.plotly_chart(
                historical_chart,
                use_container_width=True
            )

            st.divider()
            st.markdown("#### 🤖 Machine Learning Sales Prediction")

            forecast_months = st.slider(
                "Select forecast period (months)",
                min_value=1,
                max_value=12,
                value=3,
                key="ba_forecast_months"
            )

            monthly_sales["Month_Number"] = range(
                len(monthly_sales)
            )

            X = monthly_sales[["Month_Number"]]
            y = monthly_sales["Sales"]

            model = LinearRegression()
            model.fit(X, y)

            future_df = pd.DataFrame({
                "Month_Number": list(
                    range(
                        len(monthly_sales),
                        len(monthly_sales) + forecast_months
                    )
                )
            })

            future_df["Predicted Sales"] = model.predict(
                future_df[["Month_Number"]]
            ).clip(min=0)

            future_df["Order Date"] = pd.date_range(
                start=monthly_sales["Order Date"].max()
                + pd.offsets.MonthEnd(1),
                periods=forecast_months,
                freq="ME"
            )

            total_forecast = future_df["Predicted Sales"].sum()
            average_forecast = future_df["Predicted Sales"].mean()

            last_month_sales = monthly_sales["Sales"].iloc[-1]
            first_forecast = future_df["Predicted Sales"].iloc[0]

            forecast_change = (
                (first_forecast - last_month_sales)
                / abs(last_month_sales) * 100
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
                f"{forecast_change:+.2f}%"
            )

            st.divider()
            st.markdown("#### 📊 Historical vs Predicted Sales")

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
                hovermode="x unified"
            )

            st.plotly_chart(
                forecast_chart,
                use_container_width=True
            )

            st.divider()
            st.markdown("#### 📋 Detailed Forecast Results")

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

            st.download_button(
                "📥 Download Forecast CSV",
                data=future_df[
                    ["Order Date", "Predicted Sales"]
                ].to_csv(index=False).encode("utf-8"),
                file_name="sales_forecast.csv",
                mime="text/csv",
                key="ba_forecast_download"
            )

            st.info(
                "Forecasting method: Linear Regression. These are "
                "estimates based on historical monthly sales, not "
                "guaranteed future results. This simple model does "
                "not account for seasonality or external business factors."
            )


# ==================================================
# TAB 3: CUSTOMER SEGMENTATION
# ==================================================

with segmentation_tab:

    st.subheader("👥 Customer Segmentation")
    st.caption(
        "Discover customer groups and purchasing patterns using K-Means."
    )

    required_columns = [
        "Customer ID",
        "Sales",
        "Profit",
        "Quantity"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")

    else:
        customer_df = df.copy()

        for column in ["Sales", "Profit", "Quantity"]:
            customer_df[column] = pd.to_numeric(
                customer_df[column], errors="coerce"
            )

        customer_df = customer_df.dropna(
            subset=required_columns
        )

        customer_data = (
            customer_df.groupby("Customer ID")
            .agg(
                Total_Sales=("Sales", "sum"),
                Total_Profit=("Profit", "sum"),
                Total_Quantity=("Quantity", "sum"),
                Total_Orders=("Customer ID", "count")
            )
            .reset_index()
        )

        if len(customer_data) < 3:
            st.error(
                "At least 3 unique customers are required."
            )

        else:
            st.markdown("#### 📊 Customer Performance Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Customers",
                f"{len(customer_data):,}"
            )
            col2.metric(
                "Total Customer Sales",
                f"${customer_data['Total_Sales'].sum():,.2f}"
            )
            col3.metric(
                "Average Customer Sales",
                f"${customer_data['Total_Sales'].mean():,.2f}"
            )
            col4.metric(
                "Average Customer Profit",
                f"${customer_data['Total_Profit'].mean():,.2f}"
            )

            st.divider()
            st.markdown("#### 🤖 K-Means Customer Segmentation")

            clusters = st.slider(
                "Select number of customer segments",
                min_value=2,
                max_value=min(6, len(customer_data)),
                value=3,
                key="ba_customer_clusters"
            )

            features = customer_data[
                [
                    "Total_Sales",
                    "Total_Profit",
                    "Total_Quantity",
                    "Total_Orders"
                ]
            ]

            scaler = StandardScaler()
            scaled_features = scaler.fit_transform(features)

            model = KMeans(
                n_clusters=clusters,
                random_state=42,
                n_init=10
            )

            customer_data["Customer Segment"] = (
                model.fit_predict(scaled_features)
            )

            segment_sales = customer_data.groupby(
                "Customer Segment"
            )["Total_Sales"].mean()

            ordered_segments = segment_sales.sort_values().index.tolist()

            segment_names = {}

            for index, segment in enumerate(ordered_segments):

                if index == 0:
                    segment_names[segment] = "Low-Value Customers"

                elif index == len(ordered_segments) - 1:
                    segment_names[segment] = "High-Value Customers"

                else:
                    segment_names[segment] = (
                        f"Regular Customers {index}"
                    )

            customer_data["Segment Name"] = (
                customer_data["Customer Segment"].map(segment_names)
            )

            st.success(
                "Customer segmentation completed successfully!"
            )

            st.divider()
            st.markdown("#### 📈 Customer Segment Distribution")

            segment_counts = (
                customer_data["Segment Name"]
                .value_counts()
                .reset_index()
            )

            segment_counts.columns = [
                "Customer Segment",
                "Number of Customers"
            ]

            col1, col2 = st.columns(2)

            with col1:
                fig = px.pie(
                    segment_counts,
                    names="Customer Segment",
                    values="Number of Customers",
                    hole=0.55,
                    title="Customer Segment Share",
                    template="plotly_dark"
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    segment_counts,
                    x="Customer Segment",
                    y="Number of Customers",
                    color="Customer Segment",
                    title="Customers by Segment",
                    template="plotly_dark",
                    text_auto=True
                )
                st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.markdown("#### 💰 Customer Purchasing Behaviour")

            scatter = px.scatter(
                customer_data,
                x="Total_Sales",
                y="Total_Profit",
                color="Segment Name",
                size="Total_Quantity",
                hover_data=[
                    "Customer ID",
                    "Total_Orders"
                ],
                title="Customer Sales vs Profit",
                template="plotly_dark",
                opacity=0.75
            )

            st.plotly_chart(
                scatter,
                use_container_width=True
            )

            st.divider()
            st.markdown("#### 📊 Segment Performance Comparison")

            summary = (
                customer_data.groupby("Segment Name")
                .agg(
                    Customers=("Customer ID", "count"),
                    Total_Sales=("Total_Sales", "sum"),
                    Average_Sales=("Total_Sales", "mean"),
                    Average_Profit=("Total_Profit", "mean"),
                    Average_Orders=("Total_Orders", "mean")
                )
                .reset_index()
            )

            summary["Customer Share (%)"] = (
                summary["Customers"] / len(customer_data) * 100
            )

            st.dataframe(
                summary.style.format({
                    "Total_Sales": "${:,.2f}",
                    "Average_Sales": "${:,.2f}",
                    "Average_Profit": "${:,.2f}",
                    "Average_Orders": "{:.2f}",
                    "Customer Share (%)": "{:.1f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.divider()
            st.markdown("#### 👤 Customer Details")

            selected_segment = st.selectbox(
                "Filter customers by segment",
                ["All Segments"] + sorted(
                    customer_data["Segment Name"].unique().tolist()
                ),
                key="ba_customer_segment_filter"
            )

            filtered_customers = customer_data.copy()

            if selected_segment != "All Segments":
                filtered_customers = filtered_customers[
                    filtered_customers["Segment Name"] == selected_segment
                ]

            filtered_customers = filtered_customers.sort_values(
                "Total_Sales",
                ascending=False
            )

            st.caption(
                f"Displaying {len(filtered_customers):,} customers."
            )

            st.dataframe(
                filtered_customers,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "📥 Download Customer Segmentation CSV",
                data=filtered_customers.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="customer_segmentation_results.csv",
                mime="text/csv",
                key="ba_customer_download"
            )

            st.info(
                "K-Means groups customers based on sales, profit, "
                "quantity and order-line frequency. These are "
                "exploratory segments, not verified customer types."
            )


# ==================================================
# TAB 4: AI BUSINESS RECOMMENDATIONS
# ==================================================

with recommendations_tab:

    st.subheader("🤖 AI-Powered Business Recommendations")
    st.caption(
        "Discover business problems, profit opportunities "
        "and actionable strategies using Gemini AI."
    )

    # Gemini connection
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
        client = genai.Client(api_key=api_key)
    except Exception:
        client = None

    required_columns = ["Sales", "Profit"]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Required columns missing: {missing_columns}")

    else:
        analysis_df = df.dropna(
            subset=["Sales", "Profit"]
        ).copy()

        if analysis_df.empty:
            st.warning(
                "No valid Sales and Profit records found."
            )

        else:
            total_sales = analysis_df["Sales"].sum()
            total_profit = analysis_df["Profit"].sum()
            total_records = len(analysis_df)

            profit_margin = (
                total_profit / total_sales * 100
                if total_sales != 0 else 0
            )

            loss_records = int(
                (analysis_df["Profit"] < 0).sum()
            )

            profitable_records = int(
                (analysis_df["Profit"] > 0).sum()
            )

            total_orders = (
                analysis_df["Order ID"].nunique()
                if "Order ID" in analysis_df.columns
                else total_records
            )

            st.markdown("#### 📊 Business Performance")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Sales", f"${total_sales:,.2f}")
            col2.metric("Total Profit", f"${total_profit:,.2f}")
            col3.metric("Profit Margin", f"{profit_margin:.2f}%")
            col4.metric("Loss-Making Records", f"{loss_records:,}")

            col5, col6 = st.columns(2)

            col5.metric("Total Orders", f"{total_orders:,}")
            col6.metric(
                "Profitable Records",
                f"{profitable_records:,}"
            )

            # Category analysis
            st.divider()
            st.markdown("#### 📦 Category Performance")

            category_summary = pd.DataFrame()

            if "Category" in analysis_df.columns:
                category_summary = (
                    analysis_df.groupby("Category")
                    .agg(
                        Sales=("Sales", "sum"),
                        Profit=("Profit", "sum")
                    )
                    .reset_index()
                )

                category_summary["Profit Margin (%)"] = (
                    category_summary["Profit"]
                    / category_summary["Sales"].replace(0, np.nan)
                    * 100
                ).round(2)

                chart1, chart2 = st.columns(2)

                with chart1:
                    fig = px.bar(
                        category_summary,
                        x="Category",
                        y="Sales",
                        color="Category",
                        title="Sales by Category",
                        template="plotly_dark",
                        text_auto=".2s"
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(
    fig,
    use_container_width=True,
    key="category_sales_chart"
)

                with chart2:
                    fig = px.bar(
                        category_summary,
                        x="Category",
                        y="Profit",
                        color="Profit",
                        color_continuous_scale="Viridis",
                        title="Profit by Category",
                        template="plotly_dark",
                        text_auto=".2s"
                    )
                    st.plotly_chart(
    fig,
    use_container_width=True,
    key="category_profit_chart"
)
                st.dataframe(
                    category_summary.round(2),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("Category column is not available.")

            # Regional analysis
            st.divider()
            st.markdown("#### 🌍 Regional Performance")

            region_summary = pd.DataFrame()

            if "Region" in analysis_df.columns:
                region_summary = (
                    analysis_df.groupby("Region")
                    .agg(
                        Sales=("Sales", "sum"),
                        Profit=("Profit", "sum")
                    )
                    .reset_index()
                    .sort_values("Sales", ascending=False)
                )

                chart1, chart2 = st.columns(2)

                with chart1:
                    fig = px.pie(
                        region_summary,
                        names="Region",
                        values="Sales",
                        hole=0.5,
                        title="Regional Sales Distribution",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with chart2:
                    fig = px.bar(
                        region_summary,
                        x="Region",
                        y="Profit",
                        color="Profit",
                        color_continuous_scale="Viridis",
                        title="Regional Profit Performance",
                        template="plotly_dark"
                    )
                    st.plotly_chart(
    fig,
    use_container_width=True,
    key="regional_profit_chart"
)

                st.dataframe(
                    region_summary.round(2),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("Region column is not available.")

            # Discount analysis
            st.divider()
            st.markdown("#### 🏷️ Discount Analysis")

            discount_summary = pd.DataFrame()

            if "Discount" in analysis_df.columns:
                discount_df = analysis_df.copy()

                discount_df["Discount"] = pd.to_numeric(
                    discount_df["Discount"],
                    errors="coerce"
                )

                discount_df = discount_df.dropna(
                    subset=["Discount"]
                )

                if not discount_df.empty:
                    discount_df["Discount Range"] = pd.cut(
                        discount_df["Discount"],
                        bins=[-0.001, 0.1, 0.2, 0.3, 0.5, 1.0],
                        labels=[
                            "0–10%",
                            "10–20%",
                            "20–30%",
                            "30–50%",
                            "50–100%"
                        ],
                        include_lowest=True
                    )

                    discount_summary = (
                        discount_df.groupby(
                            "Discount Range",
                            observed=True
                        )
                        .agg(
                            Records=("Sales", "count"),
                            Sales=("Sales", "sum"),
                            Profit=("Profit", "sum")
                        )
                        .reset_index()
                    )

                    fig = px.bar(
                        discount_summary,
                        x="Discount Range",
                        y="Profit",
                        color="Profit",
                        color_continuous_scale="RdYlGn",
                        title="Profit by Discount Range",
                        template="plotly_dark",
                        text_auto=".2s"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        discount_summary.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info("No valid discount information available.")

            else:
                st.info("Discount column is not available.")

            # Lowest-profit products
            st.divider()
            st.markdown("#### ⚠️ Products Requiring Attention")

            product_summary = pd.DataFrame()

            if "Product Name" in analysis_df.columns:
                product_summary = (
                    analysis_df.groupby("Product Name")
                    .agg(
                        Sales=("Sales", "sum"),
                        Profit=("Profit", "sum")
                    )
                    .sort_values("Profit")
                    .head(10)
                    .reset_index()
                )

                fig = px.bar(
                    product_summary,
                    x="Profit",
                    y="Product Name",
                    orientation="h",
                    color="Profit",
                    color_continuous_scale="RdYlGn",
                    title="10 Lowest-Profit Products",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    product_summary.round(2),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("Product Name column is not available.")

            # Automated observations
            st.divider()
            st.markdown("#### 🔎 Automated Business Observations")

            observations = []

            if not category_summary.empty:
                best_category = category_summary.loc[
                    category_summary["Sales"].idxmax()
                ]

                observations.append(
                    f"**Top sales category:** "
                    f"{best_category['Category']} "
                    f"with ${best_category['Sales']:,.2f} in sales."
                )

                valid_margins = category_summary.dropna(
                    subset=["Profit Margin (%)"]
                )

                if not valid_margins.empty:
                    lowest_margin = valid_margins.loc[
                        valid_margins["Profit Margin (%)"].idxmin()
                    ]

                    observations.append(
                        f"**Lowest category profit margin:** "
                        f"{lowest_margin['Category']} "
                        f"({lowest_margin['Profit Margin (%)']:.2f}%)."
                    )

            if not region_summary.empty:
                best_region = region_summary.loc[
                    region_summary["Sales"].idxmax()
                ]

                observations.append(
                    f"**Top sales region:** {best_region['Region']} "
                    f"with ${best_region['Sales']:,.2f} in sales."
                )

            if loss_records > 0:
                observations.append(
                    f"**Loss-making transactions:** {loss_records:,} "
                    "records have negative profit."
                )

            observations.append(
                f"**Overall profit margin:** {profit_margin:.2f}%."
            )

            for observation in observations:
                st.markdown(f"- {observation}")

            # Gemini recommendations
            st.divider()
            st.markdown("#### 🧠 Gemini Business Recommendations")

            if client is None:
                st.error(
                    "Gemini API connection unavailable. "
                    "Check your .streamlit/secrets.toml configuration."
                )

            if st.button(
                "✨ Generate AI Business Recommendations",
                type="primary",
                use_container_width=True,
                key="ba_generate_recommendations"
            ):

                if client is None:
                    st.error("Gemini API is not connected.")

                else:
                    business_context = f"""
BUSINESS PERFORMANCE

Total Sales: {total_sales:.2f}
Total Profit: {total_profit:.2f}
Profit Margin: {profit_margin:.2f}%
Total Records: {total_records}
Total Orders: {total_orders}
Loss-Making Records: {loss_records}

CATEGORY PERFORMANCE:
{category_summary.to_string(index=False) if not category_summary.empty else "Not available"}

REGIONAL PERFORMANCE:
{region_summary.to_string(index=False) if not region_summary.empty else "Not available"}

DISCOUNT PERFORMANCE:
{discount_summary.to_string(index=False) if not discount_summary.empty else "Not available"}

LOWEST-PROFIT PRODUCTS:
{product_summary.to_string(index=False) if not product_summary.empty else "Not available"}
"""

                    prompt = f"""
You are a professional business data analyst.

Analyze the supplied business dataset summary.

Provide these sections:

1. Executive Summary
2. Major Business Problems
3. Category Improvement Opportunities
4. Regional Opportunities
5. Discount and Profit Analysis
6. Products Requiring Attention
7. Five Practical Business Recommendations
8. Management Action Plan

Rules:
- Use only the supplied data.
- Never invent statistics.
- Explain findings in simple professional language.
- Distinguish actual observations from suggestions.
- Make recommendations practical and specific.
- Format the answer using Markdown.

BUSINESS DATA:
{business_context}
"""

                    with st.spinner(
                        "🧠 Gemini is analyzing your business performance..."
                    ):

                        models_to_try = [
                            "gemini-3.5-flash-lite",
                            "gemini-2.5-flash"
                        ]

                        response_text = None
                        errors = []

                        for model_name in models_to_try:
                            try:
                                response = client.models.generate_content(
                                    model=model_name,
                                    contents=prompt
                                )

                                if response.text:
                                    response_text = response.text
                                    break

                            except Exception as error:
                                errors.append(
                                    f"{model_name}: {str(error)}"
                                )

                        if response_text:
                            st.session_state.business_recommendations = (
                                response_text
                            )

                        else:
                            st.error(
                                "Gemini could not generate recommendations. "
                                "Please try again later."
                            )

                            if errors:
                                with st.expander("View API error details"):
                                    for error in errors:
                                        st.write(error)

            if "business_recommendations" in st.session_state:
                st.divider()
                st.markdown("#### 📈 AI Analysis Results")

                st.markdown(
                    st.session_state.business_recommendations
                )

                st.download_button(
                    "📥 Download AI Recommendations",
                    data=st.session_state.business_recommendations,
                    file_name="ai_business_recommendations.md",
                    mime="text/markdown",
                    key="ba_recommendations_download"
                )

            # Export business analysis
            st.divider()
            st.markdown("#### ⬇️ Export Business Analysis")

            summary_parts = []

            if not category_summary.empty:
                summary_parts.append(
                    category_summary.assign(Analysis="Category")
                )

            if not region_summary.empty:
                summary_parts.append(
                    region_summary.assign(Analysis="Region")
                )

            if summary_parts:
                export_df = pd.concat(
                    summary_parts,
                    ignore_index=True
                )

                st.download_button(
                    "Download Business Analysis CSV",
                    data=export_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="business_analysis_summary.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="ba_business_export"
                )

            st.info(
                "AI-generated recommendations are suggestions, not "
                "guaranteed business outcomes. Validate important "
                "decisions using your business context."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Business Analytics | Python · Streamlit · Plotly · Scikit-learn · Gemini"
)
