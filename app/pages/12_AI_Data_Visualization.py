
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import sys
from pathlib import Path

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 AI Data Visualization Studio")

st.write(
    "Explore your dataset, discover patterns and create "
    "interactive visualizations using customizable charts."
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

data = df.copy()

numeric_columns = data.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = [
    column for column in data.columns
    if column not in numeric_columns
]

date_columns = [
    column for column in data.columns
    if pd.api.types.is_datetime64_any_dtype(data[column])
]

all_columns = data.columns.tolist()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(data):,}")
col2.metric("Total Columns", len(data.columns))
col3.metric("Numeric Columns", len(numeric_columns))
col4.metric("Categorical Columns", len(categorical_columns))

with st.expander("📋 Preview Dataset"):

    st.dataframe(
        data.head(20),
        use_container_width=True,
        hide_index=True
    )

st.divider()


# --------------------------------------------------
# AUTOMATIC CHART RECOMMENDATIONS
# --------------------------------------------------

st.subheader("💡 Recommended Visualizations")

recommendations = []

if numeric_columns:

    recommendations.append(
        "Histogram — understand the distribution of numeric data."
    )

if len(numeric_columns) >= 2:

    recommendations.append(
        "Correlation Heatmap — identify relationships between numeric columns."
    )

if categorical_columns and numeric_columns:

    recommendations.append(
        "Bar Chart — compare numeric values across categories."
    )

if len(numeric_columns) >= 2:

    recommendations.append(
        "Scatter Plot — explore relationships between numeric variables."
    )

if date_columns and numeric_columns:

    recommendations.append(
        "Line Chart — explore trends over time."
    )

if categorical_columns:

    recommendations.append(
        "Pie Chart — understand category proportions."
    )

if not recommendations:

    recommendations.append(
        "Explore your dataset using the available table and chart options."
    )

for recommendation in recommendations:
    st.markdown(f"- {recommendation}")

st.divider()


# --------------------------------------------------
# VISUALIZATION SETTINGS
# --------------------------------------------------

st.subheader("⚙️ Visualization Builder")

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
    "Choose Visualization Type",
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

color_options = [
    "Default",
    "Category",
    "Region",
    "Segment"
]

available_color_options = [
    option for option in color_options
    if option == "Default" or option in data.columns
]

color_choice = st.selectbox(
    "Color Grouping",
    available_color_options
)

color_column = (
    None if color_choice == "Default"
    else color_choice
)

# Category filter
if categorical_columns:

    filter_column = st.selectbox(
        "Optional Category Filter",
        ["No Filter"] + categorical_columns
    )

    if filter_column != "No Filter":

        filter_values = (
            data[filter_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_values = st.multiselect(
            f"Select {filter_column} values",
            options=sorted(filter_values),
            default=sorted(filter_values)
        )

        data = data[
            data[filter_column]
            .astype(str)
            .isin(selected_values)
        ]

st.caption(
    f"Current visualization dataset: {len(data):,} records."
)


# --------------------------------------------------
# CHART GENERATION
# --------------------------------------------------

fig = None

try:

    if data.empty:

        st.warning("No records available for the selected filters.")
        st.stop()

    # ----------------------------------------------
    # CORRELATION HEATMAP
    # ----------------------------------------------

    if chart_type == "Correlation Heatmap":

        if len(numeric_columns) < 2:

            st.warning(
                "At least two numeric columns are required."
            )

        else:

            correlation = data[numeric_columns].corr()

            fig = px.imshow(
                correlation,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title=chart_title,
                template=theme
            )

    # ----------------------------------------------
    # HISTOGRAM
    # ----------------------------------------------

    elif chart_type == "Histogram":

        if not numeric_columns:

            st.warning("No numeric columns available.")

        else:

            column = st.selectbox(
                "Select Numeric Column",
                numeric_columns
            )

            bins = st.slider(
                "Number of Bins",
                min_value=5,
                max_value=100,
                value=30
            )

            fig = px.histogram(
                data,
                x=column,
                color=color_column,
                nbins=bins,
                marginal="box",
                title=chart_title,
                template=theme
            )

    # ----------------------------------------------
    # PIE CHART
    # ----------------------------------------------

    elif chart_type == "Pie Chart":

        if not categorical_columns:

            st.warning("No categorical columns available.")

        else:

            category_column = st.selectbox(
                "Select Category Column",
                categorical_columns
            )

            value_options = [
                "Record Count"
            ] + numeric_columns

            value_column = st.selectbox(
                "Select Value Column",
                value_options
            )

            if value_column == "Record Count":

                chart_data = (
                    data[category_column]
                    .fillna("Missing")
                    .astype(str)
                    .value_counts()
                    .head(20)
                    .reset_index()
                )

                chart_data.columns = [
                    category_column,
                    "Count"
                ]

                fig = px.pie(
                    chart_data,
                    names=category_column,
                    values="Count",
                    title=chart_title,
                    template=theme,
                    hole=0.35
                )

            else:

                chart_data = data.copy()

                chart_data[category_column] = (
                    chart_data[category_column]
                    .fillna("Missing")
                    .astype(str)
                )

                chart_data = (
                    chart_data.groupby(
                        category_column,
                        observed=True
                    )[value_column]
                    .sum()
                    .reset_index()
                    .nlargest(20, value_column)
                )

                fig = px.pie(
                    chart_data,
                    names=category_column,
                    values=value_column,
                    title=chart_title,
                    template=theme,
                    hole=0.35
                )

    # ----------------------------------------------
    # BAR CHART
    # ----------------------------------------------

    elif chart_type == "Bar Chart":

        if not numeric_columns:

            st.warning("A numeric column is required.")

        else:

            col1, col2 = st.columns(2)

            with col1:

                x_column = st.selectbox(
                    "Select Category / X-axis",
                    all_columns
                )

            with col2:

                y_column = st.selectbox(
                    "Select Numeric / Y-axis",
                    numeric_columns
                )

            aggregation = st.selectbox(
                "Aggregation Method",
                ["Sum", "Mean", "Count", "Median"]
            )

            chart_data = data.copy()

            if x_column == y_column:

                st.warning(
                    "Choose different columns for the X and Y axes."
                )

            else:

                if aggregation == "Sum":

                    grouped = chart_data.groupby(
                        x_column,
                        dropna=False,
                        observed=True
                    )[y_column].sum()

                elif aggregation == "Mean":

                    grouped = chart_data.groupby(
                        x_column,
                        dropna=False,
                        observed=True
                    )[y_column].mean()

                elif aggregation == "Median":

                    grouped = chart_data.groupby(
                        x_column,
                        dropna=False,
                        observed=True
                    )[y_column].median()

                else:

                    grouped = chart_data.groupby(
                        x_column,
                        dropna=False,
                        observed=True
                    )[y_column].count()

                chart_data = grouped.reset_index()

                chart_data[x_column] = (
                    chart_data[x_column]
                    .fillna("Missing")
                    .astype(str)
                )

                chart_data = chart_data.nlargest(
                    30,
                    y_column
                )

                fig = px.bar(
                    chart_data,
                    x=x_column,
                    y=y_column,
                    color=color_column if color_column in chart_data.columns else None,
                    title=chart_title,
                    template=theme,
                    text_auto=".2s"
                )

    # ----------------------------------------------
    # LINE CHART
    # ----------------------------------------------

    elif chart_type == "Line Chart":

        if not numeric_columns:

            st.warning("A numeric column is required.")

        else:

            col1, col2 = st.columns(2)

            with col1:

                x_column = st.selectbox(
                    "Select X-axis",
                    all_columns
                )

            with col2:

                y_column = st.selectbox(
                    "Select Y-axis",
                    numeric_columns
                )

            if x_column == y_column:

                st.warning(
                    "Choose different columns for the X and Y axes."
                )

            else:

                chart_data = data.copy()

                if pd.api.types.is_datetime64_any_dtype(
                    chart_data[x_column]
                ):

                    chart_data = chart_data.sort_values(
                        x_column
                    )

                fig = px.line(
                    chart_data,
                    x=x_column,
                    y=y_column,
                    color=color_column,
                    markers=True,
                    title=chart_title,
                    template=theme
                )

    # ----------------------------------------------
    # SCATTER PLOT
    # ----------------------------------------------

    elif chart_type == "Scatter Plot":

        if len(numeric_columns) < 2:

            st.warning(
                "At least two numeric columns are required."
            )

        else:

            col1, col2 = st.columns(2)

            with col1:

                x_column = st.selectbox(
                    "Select X-axis",
                    numeric_columns
                )

            with col2:

                y_column = st.selectbox(
                    "Select Y-axis",
                    [
                        column for column in numeric_columns
                        if column != x_column
                    ]
                )

            fig = px.scatter(
                data,
                x=x_column,
                y=y_column,
                color=color_column,
                hover_data=all_columns[:5],
                title=chart_title,
                template=theme,
                opacity=0.75
            )

    # ----------------------------------------------
    # BOX PLOT
    # ----------------------------------------------

    elif chart_type == "Box Plot":

        if not numeric_columns:

            st.warning("A numeric column is required.")

        else:

            col1, col2 = st.columns(2)

            with col1:

                x_options = [
                    "No Grouping"
                ] + categorical_columns

                x_column = st.selectbox(
                    "Select Grouping Column",
                    x_options
                )

            with col2:

                y_column = st.selectbox(
                    "Select Numeric Column",
                    numeric_columns
                )

            fig = px.box(
                data,
                x=None if x_column == "No Grouping" else x_column,
                y=y_column,
                color=color_column,
                title=chart_title,
                template=theme,
                points="outliers"
            )

    # ----------------------------------------------
    # DISPLAY CHART
    # ----------------------------------------------

    if fig is not None:

        fig.update_layout(
            title_x=0.5,
            font=dict(size=12),
            margin=dict(l=30, r=30, t=70, b=30)
        )

        st.divider()

        st.subheader("📈 Generated Visualization")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ------------------------------------------
        # CHART INSIGHTS
        # ------------------------------------------

        st.subheader("💡 Visualization Summary")

        st.write(
            f"- Chart type: {chart_type}"
        )

        st.write(
            f"- Records analyzed: {len(data):,}"
        )

        st.write(
            f"- Columns available: {data.shape[1]}"
        )

        if chart_type == "Correlation Heatmap" and len(numeric_columns) >= 2:

            correlation_values = (
                data[numeric_columns]
                .corr()
                .abs()
                .where(
                    np.triu(
                        np.ones(
                            (len(numeric_columns), len(numeric_columns)),
                            dtype=bool
                        ),
                        k=1
                    )
                )
                .stack()
            )

            if not correlation_values.empty:

                strongest_pair = correlation_values.idxmax()

                st.write(
                    f"- Strongest absolute correlation: "
                    f"{strongest_pair[0]} and {strongest_pair[1]} "
                    f"({correlation_values.max():.2f})"
                )

        # ------------------------------------------
        # DOWNLOAD CHART
        # ------------------------------------------

        st.divider()

        st.subheader("📥 Export Visualization")

        chart_html = pio.to_html(
            fig,
            full_html=True,
            include_plotlyjs=True
        )

        st.download_button(
            "⬇️ Download Interactive Chart (HTML)",
            data=chart_html,
            file_name="interactive_visualization.html",
            mime="text/html",
            use_container_width=True
        )

except Exception as error:

    st.error(f"Visualization error: {error}")


# --------------------------------------------------
# DOWNLOAD DATASET
# --------------------------------------------------

st.divider()

st.subheader("📥 Download Dataset")

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "⬇️ Download Original Dataset as CSV",
    data=csv_data,
    file_name="visualization_dataset.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Interactive Data Visualization Studio"
)
