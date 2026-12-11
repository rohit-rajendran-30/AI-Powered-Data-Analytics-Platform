
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

st.title("👥 Customer Segmentation")
st.caption(
    "Discover customer groups and purchasing patterns using K-Means Machine Learning."
)

df = get_dataset()

if df is None:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

try:
    # --------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------

    required_columns = [
        "Customer ID",
        "Sales",
        "Profit",
        "Quantity"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        st.stop()

    df = df.copy()

    for column in ["Sales", "Profit", "Quantity"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=required_columns)

    if df.empty:
        st.error("No valid customer records found.")
        st.stop()

    # --------------------------------------------------
    # CUSTOMER METRICS
    # --------------------------------------------------

    customer_data = (
        df.groupby("Customer ID")
        .agg(
            Total_Sales=("Sales", "sum"),
            Total_Profit=("Profit", "sum"),
            Total_Quantity=("Quantity", "sum"),
            Total_Orders=("Customer ID", "count")
        )
        .reset_index()
    )

    if len(customer_data) < 3:
        st.error("At least 3 unique customers are required.")
        st.stop()

    st.subheader("📊 Customer Performance Overview")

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

    # --------------------------------------------------
    # K-MEANS MODEL
    # --------------------------------------------------

    st.subheader("🤖 K-Means Customer Segmentation")

    clusters = st.slider(
        "Select number of customer segments",
        min_value=2,
        max_value=min(6, len(customer_data)),
        value=3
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

    # --------------------------------------------------
    # SEGMENT LABELS
    # --------------------------------------------------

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
            segment_names[segment] = f"Regular Customers {index}"

    customer_data["Segment Name"] = (
        customer_data["Customer Segment"].map(segment_names)
    )

    st.success("Customer segmentation completed successfully!")

    # --------------------------------------------------
    # SEGMENT DISTRIBUTION
    # --------------------------------------------------

    st.subheader("📈 Customer Segment Distribution")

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
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Bold
        )

        fig.update_layout(height=420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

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

        fig.update_layout(height=420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------
    # CUSTOMER BEHAVIOUR
    # --------------------------------------------------

    st.subheader("💰 Customer Purchasing Behaviour")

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

    scatter.update_layout(height=500)

    st.plotly_chart(
        scatter,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # SEGMENT PERFORMANCE
    # --------------------------------------------------

    st.subheader("📊 Segment Performance Comparison")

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

    # --------------------------------------------------
    # CUSTOMER DETAILS
    # --------------------------------------------------

    st.subheader("👤 Customer Details")

    selected_segment = st.selectbox(
        "Filter customers by segment",
        ["All Segments"] + sorted(
            customer_data["Segment Name"].unique().tolist()
        )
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
        f"Displaying {len(filtered_customers):,} customers"
    )

    st.dataframe(
        filtered_customers,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------------------------

    csv = filtered_customers.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Customer Segmentation CSV",
        data=csv,
        file_name="customer_segmentation_results.csv",
        mime="text/csv"
    )

    st.info(
        "K-Means groups customers based on sales, profit, "
        "quantity and order-line frequency. These are exploratory "
        "segments, not verified customer types."
    )

    st.caption(
        "AI-Powered Data Analytics Platform · Customer Segmentation"
    )

except Exception as e:
    st.error(f"Unable to process dataset: {e}")
