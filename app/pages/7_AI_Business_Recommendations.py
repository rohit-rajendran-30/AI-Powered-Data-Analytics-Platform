
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("💡 AI-Powered Business Recommendations")
st.caption(
    "Discover business problems, profit opportunities "
    "and actionable strategies using Gemini AI."
)

# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    client = None

# --------------------------------------------------
# DATASET
# --------------------------------------------------

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Upload a CSV or Excel file "
        "on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

required_columns = ["Sales", "Profit"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Required columns missing: {missing_columns}")
    st.stop()

analysis_df = df.copy()

analysis_df["Sales"] = pd.to_numeric(
    analysis_df["Sales"], errors="coerce"
)

analysis_df["Profit"] = pd.to_numeric(
    analysis_df["Profit"], errors="coerce"
)

analysis_df = analysis_df.dropna(
    subset=["Sales", "Profit"]
)

if analysis_df.empty:
    st.warning("No valid Sales and Profit records found.")
    st.stop()

# --------------------------------------------------
# BUSINESS PERFORMANCE
# --------------------------------------------------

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

st.divider()
st.subheader("📊 Business Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Profit", f"${total_profit:,.2f}")
col3.metric("Profit Margin", f"{profit_margin:.2f}%")
col4.metric("Loss-Making Records", f"{loss_records:,}")

col5, col6 = st.columns(2)

col5.metric("Total Orders", f"{total_orders:,}")
col6.metric("Profitable Records", f"{profitable_records:,}")

# --------------------------------------------------
# CATEGORY ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("📦 Category Performance")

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
        / category_summary["Sales"].replace(0, float("nan"))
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
        st.plotly_chart(fig, use_container_width=True)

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
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        category_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Category column is not available.")

# --------------------------------------------------
# REGIONAL ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("🌍 Regional Performance")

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
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        region_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Region column is not available.")

# --------------------------------------------------
# DISCOUNT ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("🏷️ Discount Analysis")

discount_summary = pd.DataFrame()

if "Discount" in analysis_df.columns:

    analysis_df["Discount"] = pd.to_numeric(
        analysis_df["Discount"], errors="coerce"
    )

    discount_df = analysis_df.dropna(
        subset=["Discount"]
    ).copy()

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

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            discount_summary.round(2),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No valid discount information available.")

else:
    st.info("Discount column is not available.")

# --------------------------------------------------
# LOWEST-PROFIT PRODUCTS
# --------------------------------------------------

st.divider()
st.subheader("⚠️ Products Requiring Attention")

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

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        product_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Product Name column is not available.")

# --------------------------------------------------
# AUTOMATED BUSINESS OBSERVATIONS
# --------------------------------------------------

st.divider()
st.subheader("🔎 Automated Business Observations")

observations = []

if not category_summary.empty:
    best_category = category_summary.loc[
        category_summary["Sales"].idxmax()
    ]

    observations.append(
        f"**Top sales category:** {best_category['Category']} "
        f"with ${best_category['Sales']:,.2f} in sales."
    )

    lowest_margin = category_summary.loc[
        category_summary["Profit Margin (%)"].idxmin()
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

if total_sales != 0:
    observations.append(
        f"**Overall profit margin:** {profit_margin:.2f}%."
    )

for observation in observations:
    st.markdown(f"- {observation}")

# --------------------------------------------------
# GEMINI BUSINESS RECOMMENDATIONS
# --------------------------------------------------

st.divider()
st.subheader("🤖 AI Business Recommendations")

st.write(
    "Ask Gemini to analyze your business performance and "
    "suggest practical improvements."
)

if client is None:
    st.error(
        "Gemini API connection unavailable. "
        "Check your .streamlit/secrets.toml configuration."
    )

if st.button(
    "✨ Generate AI Business Recommendations",
    type="primary",
    use_container_width=True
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
    st.subheader("📈 AI Analysis Results")

    st.markdown(
        st.session_state.business_recommendations
    )

# --------------------------------------------------
# DOWNLOAD BUSINESS SUMMARY
# --------------------------------------------------

st.divider()
st.subheader("⬇️ Export Business Analysis")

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

    csv = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Business Analysis CSV",
        data=csv,
        file_name="business_analysis_summary.csv",
        mime="text/csv",
        use_container_width=True
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.info(
    "AI-generated recommendations are suggestions, not guaranteed "
    "business outcomes. Validate important decisions using your "
    "business context."
)

st.caption(
    "Powered by Google Gemini AI · Pandas · Plotly · Streamlit"
)
