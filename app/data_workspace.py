
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 Data Workspace")
st.write(
    "Explore datasets, understand data quality, discover patterns "
    "and build interactive visualizations."
)

df = get_dataset()

if df is None or df.empty:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

data = df.copy()

st.success(f"Connected Dataset: {get_dataset_name()}")

numeric_columns = data.select_dtypes(include="number").columns.tolist()

categorical_columns = [
    c for c in data.columns if c not in numeric_columns
]

date_columns = [
    c for c in data.columns
    if pd.api.types.is_datetime64_any_dtype(data[c])
]

# --------------------------------------------------
# WORKSPACE TABS
# --------------------------------------------------

overview_tab, explore_tab, visualize_tab, export_tab = st.tabs(
    ["📊 Overview", "🔍 Explore Data", "📈 Visualize", "📥 Export"]
)


# ==================================================
# TAB 1: OVERVIEW
# ==================================================

with overview_tab:

    st.subheader("Dataset Overview")

    missing = int(data.isnull().sum().sum())
    duplicates = int(data.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(data):,}")
    c2.metric("Total Columns", len(data.columns))
    c3.metric("Missing Values", f"{missing:,}")
    c4.metric("Duplicate Rows", f"{duplicates:,}")

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Data Quality")

    total_cells = data.size
    quality_score = (
        100 * (1 - missing / total_cells)
        if total_cells else 0
    )

    st.metric("Completeness Score", f"{quality_score:.1f}%")
    st.progress(quality_score / 100)

    if missing:
        st.warning(f"Found {missing:,} missing values.")
    else:
        st.success("No missing values found.")

    if duplicates:
        st.warning(f"Found {duplicates:,} duplicate rows.")
    else:
        st.success("No duplicate rows found.")

    st.divider()

    st.subheader("Column Information")

    column_info = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TAB 2: EXPLORE DATA
# ==================================================

with explore_tab:

    st.subheader("Statistical Analysis")

    st.dataframe(
        data.describe(include="all").T,
        use_container_width=True
    )

    st.divider()

    st.subheader("Numerical Insights")

    if numeric_columns:

        for column in numeric_columns[:10]:

            series = data[column].dropna()

            if series.empty:
                continue

            with st.expander(f"📌 {column}"):

                c1, c2, c3 = st.columns(3)

                c1.metric("Highest", f"{series.max():,.2f}")
                c2.metric("Lowest", f"{series.min():,.2f}")
                c3.metric("Average", f"{series.mean():,.2f}")

    else:
        st.info("No numerical columns found.")

    st.divider()

    st.subheader("Categorical Insights")

    if categorical_columns:

        selected_category = st.selectbox(
            "Select a categorical column",
            categorical_columns,
            key="workspace_category"
        )

        category_counts = (
            data[selected_category]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(15)
            .reset_index()
        )

        category_counts.columns = ["Category", "Count"]

        st.write("Most frequent values")

        st.dataframe(
            category_counts,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No categorical columns found.")

    st.divider()

    st.subheader("Relationship Analysis")

    if "Sales" in data.columns and "Profit" in data.columns:

        color_column = (
            "Category" if "Category" in data.columns else None
        )

        fig = px.scatter(
            data,
            x="Sales",
            y="Profit",
            color=color_column,
            opacity=0.7,
            template="plotly_dark",
            title="Sales vs Profit"
        )

        st.plotly_chart(fig, use_container_width=True)

    elif len(numeric_columns) >= 2:

        fig = px.scatter(
            data,
            x=numeric_columns[0],
            y=numeric_columns[1],
            template="plotly_dark",
            title="Numerical Relationship"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("At least two numerical columns are needed.")


# ==================================================
# TAB 3: VISUALIZATION STUDIO
# ==================================================

with visualize_tab:

    st.subheader("Interactive Visualization Builder")

    chart_types = [
        "Bar Chart",
        "Line Chart",
        "Scatter Plot",
        "Histogram",
        "Box Plot",
        "Pie Chart",
        "Correlation Heatmap"
    ]

    chart_type = st.selectbox(
        "Choose Chart Type",
        chart_types
    )

    chart_title = st.text_input(
        "Chart Title",
        value=f"{chart_type} - Data Analysis"
    )

    theme = st.selectbox(
        "Chart Theme",
        [
            "plotly_dark",
            "plotly",
            "ggplot2",
            "seaborn",
            "simple_white"
        ]
    )

    color_options = ["Default"] + data.columns.tolist()

    color_choice = st.selectbox(
        "Color Grouping",
        color_options
    )

    color_column = (
        None if color_choice == "Default" else color_choice
    )

    chart_data = data.copy()

    if categorical_columns:

        filter_column = st.selectbox(
            "Optional Category Filter",
            ["No Filter"] + categorical_columns
        )

        if filter_column != "No Filter":

            values = sorted(
                chart_data[filter_column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_values = st.multiselect(
                f"Filter {filter_column}",
                values,
                default=values
            )

            chart_data = chart_data[
                chart_data[filter_column]
                .astype(str)
                .isin(selected_values)
            ]

    st.caption(f"Records available: {len(chart_data):,}")

    if chart_data.empty:
        st.warning("No records match the selected filters.")

    else:

        fig = None

        try:

            if chart_type == "Correlation Heatmap":

                if len(numeric_columns) >= 2:

                    fig = px.imshow(
                        chart_data[numeric_columns].corr(),
                        text_auto=".2f",
                        aspect="auto",
                        color_continuous_scale="RdBu_r",
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("At least two numerical columns are required.")

            elif chart_type == "Histogram":

                if numeric_columns:

                    column = st.selectbox(
                        "Select Numerical Column",
                        numeric_columns
                    )

                    bins = st.slider(
                        "Number of Bins",
                        5, 100, 30
                    )

                    fig = px.histogram(
                        chart_data,
                        x=column,
                        color=color_column,
                        nbins=bins,
                        marginal="box",
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("No numerical columns available.")

            elif chart_type == "Pie Chart":

                if categorical_columns:

                    category = st.selectbox(
                        "Category Column",
                        categorical_columns
                    )

                    value_options = ["Record Count"] + numeric_columns

                    value = st.selectbox(
                        "Value Column",
                        value_options
                    )

                    if value == "Record Count":

                        summary = (
                            chart_data[category]
                            .fillna("Missing")
                            .astype(str)
                            .value_counts()
                            .head(20)
                            .reset_index()
                        )

                        summary.columns = ["Category", "Count"]

                        fig = px.pie(
                            summary,
                            names="Category",
                            values="Count",
                            hole=0.35,
                            title=chart_title,
                            template=theme
                        )

                    else:

                        summary = (
                            chart_data.groupby(
                                category,
                                dropna=False,
                                observed=True
                            )[value]
                            .sum()
                            .nlargest(20)
                            .reset_index()
                        )

                        fig = px.pie(
                            summary,
                            names=category,
                            values=value,
                            hole=0.35,
                            title=chart_title,
                            template=theme
                        )

                else:
                    st.info("No categorical columns available.")

            elif chart_type == "Bar Chart":

                if numeric_columns:

                    c1, c2 = st.columns(2)

                    with c1:
                        x = st.selectbox(
                            "X-axis",
                            data.columns.tolist()
                        )

                    with c2:
                        y = st.selectbox(
                            "Y-axis",
                            numeric_columns
                        )

                    aggregation = st.selectbox(
                        "Aggregation",
                        ["Sum", "Average", "Count"]
                    )

                    if aggregation == "Sum":
                        summary = chart_data.groupby(
                            x, dropna=False
                        )[y].sum().reset_index()

                    elif aggregation == "Average":
                        summary = chart_data.groupby(
                            x, dropna=False
                        )[y].mean().reset_index()

                    else:
                        summary = chart_data.groupby(
                            x, dropna=False
                        )[y].count().reset_index()

                    fig = px.bar(
                        summary,
                        x=x,
                        y=y,
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("A numerical column is required.")

            elif chart_type == "Line Chart":

                if numeric_columns:

                    x = st.selectbox(
                        "X-axis",
                        data.columns.tolist()
                    )

                    y = st.selectbox(
                        "Y-axis",
                        numeric_columns
                    )

                    summary = chart_data[[x, y]].dropna()

                    if summary[x].dtype == "object":
                        summary = summary.groupby(
                            x, as_index=False
                        )[y].mean()

                    else:
                        summary = summary.sort_values(x)

                    fig = px.line(
                        summary,
                        x=x,
                        y=y,
                        markers=True,
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("A numerical column is required.")

            elif chart_type == "Scatter Plot":

                if len(numeric_columns) >= 2:

                    c1, c2 = st.columns(2)

                    with c1:
                        x = st.selectbox(
                            "X-axis",
                            numeric_columns
                        )

                    with c2:
                        y = st.selectbox(
                            "Y-axis",
                            [c for c in numeric_columns if c != x]
                        )

                    fig = px.scatter(
                        chart_data,
                        x=x,
                        y=y,
                        color=color_column,
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("At least two numerical columns are required.")

            elif chart_type == "Box Plot":

                if numeric_columns:

                    y = st.selectbox(
                        "Numerical Column",
                        numeric_columns
                    )

                    x_options = ["None"] + categorical_columns

                    x = st.selectbox(
                        "Optional Category",
                        x_options
                    )

                    fig = px.box(
                        chart_data,
                        x=None if x == "None" else x,
                        y=y,
                        color=color_column,
                        title=chart_title,
                        template=theme
                    )

                else:
                    st.info("No numerical columns available.")

            if fig is not None:

                fig.update_layout(
                    height=520,
                    title_x=0.02,
                    margin=dict(l=20, r=20, t=70, b=30)
                )

                st.divider()

                st.subheader("Generated Visualization")

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Visualization Summary")

                st.write(f"Chart type: {chart_type}")
                st.write(f"Records analyzed: {len(chart_data):,}")

                if chart_type == "Correlation Heatmap":

                    corr = chart_data[numeric_columns].corr()

                    pairs = (
                        corr.abs()
                        .where(np.triu(
                            np.ones(corr.shape, dtype=bool),
                            k=1
                        ))
                        .stack()
                    )

                    if not pairs.empty:

                        strongest = pairs.idxmax()

                        st.info(
                            f"Strongest correlation: {strongest[0]} "
                            f"and {strongest[1]} "
                            f"({pairs.max():.2f})"
                        )

                chart_html = pio.to_html(
                    fig,
                    full_html=True,
                    include_plotlyjs=True
                )

                st.download_button(
                    "⬇️ Download Interactive Chart (HTML)",
                    chart_html,
                    file_name="interactive_visualization.html",
                    mime="text/html"
                )

        except Exception as error:
            st.error(f"Visualization error: {error}")


# ==================================================
# TAB 4: EXPORT
# ==================================================

with export_tab:

    st.subheader("Export Dataset")

    st.write(
        "Download the original dataset without modifying "
        "the shared dataset."
    )

    csv_data = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset as CSV",
        csv_data,
        file_name="analytics_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()

    st.subheader("Export Column Information")

    column_info = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.download_button(
        "⬇️ Download Column Report",
        column_info.to_csv(index=False).encode("utf-8"),
        file_name="column_information.csv",
        mime="text/csv",
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | Data Workspace"
)
