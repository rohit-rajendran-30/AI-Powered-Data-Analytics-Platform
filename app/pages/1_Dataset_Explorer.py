
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

st.title("📂 Dataset Explorer")
st.caption("Explore, understand and visualize your uploaded data.")

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Please upload a CSV or Excel file "
        "on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

# --------------------------------------------------
# DATASET KPI CARDS
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{df.shape[0]:,}"
)

col2.metric(
    "Total Columns",
    f"{df.shape[1]:,}"
)

col3.metric(
    "Missing Values",
    f"{int(df.isnull().sum().sum()):,}"
)

col4.metric(
    "Duplicate Rows",
    f"{int(df.duplicated().sum()):,}"
)

st.divider()

# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

st.subheader("📋 Dataset Preview")
st.caption("Preview the first 10 records in your dataset.")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# DATA TYPES
# --------------------------------------------------

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# --------------------------------------------------
# DATA VISUALIZATION
# --------------------------------------------------

st.subheader("📈 Data Visualization")
st.caption("Explore the distribution of numerical variables.")

if numeric_columns:

    selected_column = st.selectbox(
        "Select a numerical column",
        numeric_columns
    )

    fig = px.histogram(
        df,
        x=selected_column,
        title=f"{selected_column} Distribution",
        template="plotly_dark",
        color_discrete_sequence=["#8B5CF6"],
        marginal="box"
    )

    fig.update_layout(
        height=430,
        title_x=0.02,
        xaxis_title=selected_column,
        yaxis_title="Frequency",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.warning("No numerical columns found.")

st.divider()

# --------------------------------------------------
# RELATIONSHIP ANALYSIS
# --------------------------------------------------

st.subheader("🔗 Relationship Analysis")
st.caption("Understand relationships between business metrics.")

if "Sales" in df.columns and "Profit" in df.columns:

    color_column = (
        "Category" if "Category" in df.columns else None
    )

    fig = px.scatter(
        df,
        x="Sales",
        y="Profit",
        color=color_column,
        title="Sales vs Profit Analysis",
        template="plotly_dark",
        opacity=0.7
    )

    fig.update_layout(
        height=450,
        title_x=0.02
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.info(
        "Sales and Profit columns are required "
        "for this relationship analysis."
    )

st.divider()

# --------------------------------------------------
# CORRELATION HEATMAP
# --------------------------------------------------

st.subheader("🔥 Correlation Analysis")
st.caption("Identify relationships between numerical variables.")

if len(numeric_columns) >= 2:

    correlation = df[numeric_columns].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap",
        aspect="auto",
        template="plotly_dark"
    )

    fig.update_layout(
        height=550,
        title_x=0.02
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.info(
        "At least two numerical columns are required "
        "for correlation analysis."
    )

st.divider()

# --------------------------------------------------
# AUTOMATED DATA INSIGHTS
# --------------------------------------------------

st.subheader("🤖 Automated Data Insights")
st.caption("Automatically discover important dataset characteristics.")

if not df.empty:

    missing_count = int(df.isnull().sum().sum())

    if missing_count == 0:
        st.success("✅ No missing values found!")
    else:
        st.warning(
            f"⚠️ Your dataset contains {missing_count:,} missing values."
        )

    if numeric_columns:

        st.markdown("#### 📌 Numerical Insights")

        for column in numeric_columns[:5]:

            highest = df[column].max()
            lowest = df[column].min()
            average = df[column].mean()

            if pd.notna(highest) and pd.notna(lowest) and pd.notna(average):

                st.markdown(
                    f"""
                    **{column}**

                    - Highest: `{highest:,.2f}`
                    - Lowest: `{lowest:,.2f}`
                    - Average: `{average:,.2f}`
                    """
                )

    if categorical_columns:

        st.markdown("#### 🏷️ Categorical Insights")

        selected_category = categorical_columns[0]

        if not df[selected_category].dropna().empty:

            top_category = (
                df[selected_category]
                .value_counts()
                .idxmax()
            )

            st.info(
                f"Most frequent value in **{selected_category}**: "
                f"**{top_category}**"
            )

st.divider()

# --------------------------------------------------
# COLUMN INFORMATION
# --------------------------------------------------

st.subheader("📝 Column Information")

column_info = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isnull().sum().values,
    "Unique Values": df.nunique().values
})

st.dataframe(
    column_info,
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# STATISTICAL SUMMARY
# --------------------------------------------------

st.subheader("📊 Statistical Summary")

st.dataframe(
    df.describe(include="all"),
    use_container_width=True
)

st.caption(
    "AI-Powered Data Analytics Platform · Dataset Explorer"
)
