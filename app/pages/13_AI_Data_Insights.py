
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import sys
from pathlib import Path
from google import genai

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "ai_data_insights": None,
    "ai_insights_model": None,
    "ai_insights_dataset": None,
    "ai_insights_dataset_hash": None,
    "ai_insights_analysis_type": None,
    "ai_insights_question": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🧠 AI-Powered Data Insights")

st.write(
    "Discover hidden patterns, business trends, performance "
    "indicators and opportunities using automated analytics "
    "and Google Gemini AI."
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning(
        "Please upload a dataset on the Home page first."
    )
    st.stop()

dataset_name = get_dataset_name()

st.success(f"Connected Dataset: {dataset_name}")


# --------------------------------------------------
# DATASET CHANGE DETECTION
# --------------------------------------------------

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df,
        index=True
    ).values.tobytes()
).hexdigest()

if st.session_state.ai_insights_dataset_hash != dataset_hash:

    st.session_state.ai_data_insights = None
    st.session_state.ai_insights_model = None
    st.session_state.ai_insights_dataset = None
    st.session_state.ai_insights_analysis_type = None
    st.session_state.ai_insights_question = None
    st.session_state.ai_insights_dataset_hash = dataset_hash


# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
    gemini_connected = True

except Exception:
    client = None
    gemini_connected = False


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = [
    column
    for column in df.columns
    if (
        pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
    )
]

date_columns = [
    column
    for column in df.columns
    if pd.api.types.is_datetime64_any_dtype(df[column])
]

missing_values = int(df.isna().sum().sum())
duplicate_rows = int(df.duplicated().sum())

total_cells = df.shape[0] * df.shape[1]

missing_percentage = (
    missing_values / total_cells * 100
    if total_cells > 0 else 0
)

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Numeric Columns", len(numeric_columns))
col4.metric("Missing Values", f"{missing_values:,}")
col5.metric("Duplicate Rows", f"{duplicate_rows:,}")

st.progress(
    max(0, min(1, 1 - missing_percentage / 100)),
    text=f"Completeness: {100 - missing_percentage:.2f}%"
)

if gemini_connected:
    st.success("Gemini AI connection is ready.")
else:
    st.warning(
        "Gemini connection is unavailable. "
        "Automated statistical insights will still work."
    )

st.divider()


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

with st.expander("📋 View Dataset Preview"):

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# AUTOMATED STATISTICAL INSIGHTS
# --------------------------------------------------

st.subheader("📈 Automated Statistical Insights")

if numeric_columns:

    selected_metrics = st.multiselect(
        "Select numerical columns",
        numeric_columns,
        default=numeric_columns[:min(4, len(numeric_columns))]
    )

    if selected_metrics:

        st.dataframe(
            df[selected_metrics].describe().round(2),
            use_container_width=True
        )

        metric_columns = st.columns(
            min(4, len(selected_metrics))
        )

        for index, column in enumerate(selected_metrics[:4]):

            values = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            if not values.empty:

                metric_columns[index].metric(
                    f"Average {column}",
                    f"{values.mean():,.2f}"
                )

else:

    st.info("No numeric columns are available.")

st.divider()


# --------------------------------------------------
# AUTOMATIC BUSINESS FINDINGS
# --------------------------------------------------

st.subheader("💡 Automatic Business Findings")

findings = []

# Numerical findings
for column in numeric_columns[:10]:

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if not values.empty:

        findings.append(
            f"**{column}:** Average = {values.mean():,.2f}, "
            f"Minimum = {values.min():,.2f}, "
            f"Maximum = {values.max():,.2f}."
        )

# Categorical findings
for column in categorical_columns[:8]:

    top_values = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
    )

    if not top_values.empty:

        top_category = top_values.index[0]
        top_count = int(top_values.iloc[0])

        findings.append(
            f"**{column}:** Most frequent value is "
            f"'{top_category}' with {top_count:,} records."
        )

# Missing-value findings
if missing_values > 0:

    highest_missing = (
        df.isna().sum()
        .sort_values(ascending=False)
    )

    for column, count in highest_missing.head(3).items():

        if count > 0:

            findings.append(
                f"**Missing data:** {column} contains "
                f"{count:,} missing values."
            )

else:

    findings.append(
        "**Data quality:** No missing values were detected."
    )

# Duplicate findings
findings.append(
    f"**Duplicate records:** {duplicate_rows:,} duplicate rows "
    f"were detected."
)

for finding in findings[:15]:
    st.markdown(f"- {finding}")

st.divider()


# --------------------------------------------------
# CATEGORY PERFORMANCE ANALYSIS
# --------------------------------------------------

st.subheader("🏆 Category Performance Analysis")

if categorical_columns and numeric_columns:

    category_col = st.selectbox(
        "Select Category Column",
        categorical_columns,
        key="insights_category"
    )

    value_col = st.selectbox(
        "Select Numeric Metric",
        numeric_columns,
        key="insights_metric"
    )

    category_data = df.copy()

    category_data[category_col] = (
        category_data[category_col]
        .fillna("Missing")
        .astype(str)
    )

    category_summary = (
        category_data.groupby(
            category_col,
            observed=True
        )[value_col]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )

    category_summary.columns = [
        category_col,
        "Total",
        "Average",
        "Records"
    ]

    category_summary = category_summary.sort_values(
        "Total",
        ascending=False
    )

    top_category = category_summary.iloc[0]
    lowest_category = category_summary.iloc[-1]

    col1, col2 = st.columns(2)

    col1.metric(
        "Top Performing Category",
        str(top_category[category_col]),
        f"{top_category['Total']:,.2f}"
    )

    col2.metric(
        "Lowest Performing Category",
        str(lowest_category[category_col]),
        f"{lowest_category['Total']:,.2f}"
    )

    import plotly.express as px

    category_chart = px.bar(
        category_summary.head(15).sort_values(
            "Total",
            ascending=True
        ),
        x="Total",
        y=category_col,
        orientation="h",
        title=f"{value_col} by {category_col}",
        template="plotly_dark",
        color="Total",
        color_continuous_scale="Purples"
    )

    st.plotly_chart(
        category_chart,
        use_container_width=True
    )

    st.dataframe(
        category_summary,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "Category performance requires at least one "
        "categorical and one numeric column."
    )

st.divider()


# --------------------------------------------------
# DATE-BASED TREND ANALYSIS
# --------------------------------------------------

st.subheader("📅 Date-Based Trend Analysis")

if date_columns and numeric_columns:

    date_col = st.selectbox(
        "Select Date Column",
        date_columns,
        key="insights_date"
    )

    trend_metric = st.selectbox(
        "Select Trend Metric",
        numeric_columns,
        key="insights_trend_metric"
    )

    trend_data = df[[date_col, trend_metric]].copy()

    trend_data[date_col] = pd.to_datetime(
        trend_data[date_col],
        errors="coerce"
    )

    trend_data[trend_metric] = pd.to_numeric(
        trend_data[trend_metric],
        errors="coerce"
    )

    trend_data = trend_data.dropna()

    if not trend_data.empty:

        trend_data["Month"] = (
            trend_data[date_col]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        monthly_summary = (
            trend_data.groupby("Month")[trend_metric]
            .sum()
            .reset_index()
        )

        trend_chart = px.line(
            monthly_summary,
            x="Month",
            y=trend_metric,
            markers=True,
            title=f"Monthly {trend_metric} Trend",
            template="plotly_dark"
        )

        st.plotly_chart(
            trend_chart,
            use_container_width=True
        )

        best_month = monthly_summary.loc[
            monthly_summary[trend_metric].idxmax()
        ]

        worst_month = monthly_summary.loc[
            monthly_summary[trend_metric].idxmin()
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Month",
            best_month["Month"].strftime("%b %Y"),
            f"{best_month[trend_metric]:,.2f}"
        )

        col2.metric(
            "Lowest Month",
            worst_month["Month"].strftime("%b %Y"),
            f"{worst_month[trend_metric]:,.2f}"
        )

        st.dataframe(
            monthly_summary,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No valid date and numeric values are available.")

else:

    st.info(
        "Date trend analysis requires a date column and "
        "at least one numeric column. Convert date columns "
        "using Automated Data Cleaning if necessary."
    )

st.divider()


# --------------------------------------------------
# DATASET SUMMARY FOR GEMINI
# --------------------------------------------------

def create_dataset_summary(data):

    summary = []

    summary.append("DATASET OVERVIEW")
    summary.append(f"Rows: {data.shape[0]}")
    summary.append(f"Columns: {data.shape[1]}")
    summary.append(f"Column names: {list(data.columns)}")

    summary.append("\nDATA TYPES")

    summary.append(
        data.dtypes.astype(str).to_string()
    )

    summary.append("\nMISSING VALUES")

    summary.append(
        data.isna().sum().to_string()
    )

    summary.append("\nDUPLICATE ROWS")

    summary.append(
        str(data.duplicated().sum())
    )

    numeric_data = data.select_dtypes(
        include="number"
    )

    summary.append("\nNUMERICAL STATISTICS")

    if not numeric_data.empty:

        summary.append(
            numeric_data.describe()
            .round(2)
            .to_string()
        )

    else:

        summary.append("No numerical columns available.")

    summary.append("\nTOP CATEGORICAL VALUES")

    for column in categorical_columns[:10]:

        summary.append(
            f"\n{column}:\n"
            f"{data[column].fillna('Missing').astype(str).value_counts().head(5).to_string()}"
        )

    summary.append("\nDATE COLUMN INFORMATION")

    if date_columns:

        for column in date_columns:

            valid_dates = pd.to_datetime(
                data[column],
                errors="coerce"
            ).dropna()

            if not valid_dates.empty:

                summary.append(
                    f"{column}: "
                    f"{valid_dates.min()} to {valid_dates.max()}"
                )

    else:

        summary.append("No recognized datetime columns.")

    # Limit prompt size
    return "\n".join(summary)[:25000]


# --------------------------------------------------
# GEMINI AI ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("🤖 Gemini AI Business Analysis")

analysis_type = st.selectbox(
    "Choose Analysis Type",
    [
        "Complete Business Analysis",
        "Sales and Profit Analysis",
        "Customer Analysis",
        "Data Quality Analysis",
        "Risk and Opportunity Analysis"
    ]
)

custom_question = st.text_input(
    "Ask Your Own Question (Optional)",
    placeholder="Example: Which category has the highest profit?"
)

st.caption(
    "Gemini analyzes the dataset summary and statistics. "
    "It does not inspect every individual row."
)

if st.button(
    "✨ Generate AI Insights",
    type="primary",
    use_container_width=True
):

    if client is None:

        st.error(
            "Gemini is not connected. Please check "
            "your GEMINI_API_KEY in Streamlit secrets."
        )

    else:

        with st.spinner(
            "Gemini is analyzing your dataset..."
        ):

            try:

                dataset_summary = create_dataset_summary(df)

                prompt = f"""
You are a senior professional data analyst and
business intelligence consultant.

Analyze the following dataset information.

ANALYSIS TYPE:
{analysis_type}

DATASET SUMMARY:
{dataset_summary}

USER QUESTION:
{custom_question if custom_question else "Provide a complete analysis."}

Provide your response using these sections:

1. EXECUTIVE SUMMARY
Explain the dataset and its important findings.

2. KEY DATA INSIGHTS
Identify important numerical patterns and observations.

3. PERFORMANCE ANALYSIS
Identify the best and lowest performing categories
where supported by the supplied statistics.

4. TRENDS AND PATTERNS
Discuss trends only when sufficient evidence is available.

5. RISKS AND DATA QUALITY
Identify missing values, duplicate records and
potential business risks supported by the data.

6. BUSINESS OPPORTUNITIES
Highlight possible areas for improvement.

7. FIVE PRACTICAL RECOMMENDATIONS
Provide actionable recommendations based on evidence.

8. ACTION PLAN
Suggest practical next steps.

IMPORTANT RULES:

- Use actual values from the supplied dataset summary.
- Never invent facts, statistics or relationships.
- Distinguish observed facts from possible explanations.
- Do not claim to have inspected individual rows.
- If information is insufficient, clearly state that.
- Use simple professional business language.
- Format the response with clear headings and bullet points.
"""

                models_to_try = [
                    "gemini-3.5-flash-lite",
                    "gemini-2.5-flash"
                ]

                successful_response = False
                last_error = None

                for model_name in models_to_try:

                    try:

                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt
                        )

                        if response.text:

                            st.session_state.ai_data_insights = (
                                response.text
                            )

                            st.session_state.ai_insights_model = (
                                model_name
                            )

                            st.session_state.ai_insights_dataset = (
                                dataset_name
                            )

                            st.session_state.ai_insights_analysis_type = (
                                analysis_type
                            )

                            st.session_state.ai_insights_question = (
                                custom_question
                            )

                            successful_response = True
                            break

                        else:

                            last_error = (
                                "Gemini returned an empty response."
                            )

                    except Exception as error:

                        last_error = str(error)

                if successful_response:

                    st.success(
                        "AI business analysis completed successfully!"
                    )

                else:

                    st.error(
                        "Gemini analysis failed. Please try again later.\n\n"
                        f"Details: {last_error}"
                    )

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )


# --------------------------------------------------
# DISPLAY AI RESULTS
# --------------------------------------------------

if st.session_state.ai_data_insights:

    st.divider()

    st.subheader("💡 AI-Generated Business Insights")

    st.caption(
        f"Model: {st.session_state.ai_insights_model} | "
        f"Dataset: {st.session_state.ai_insights_dataset} | "
        f"Analysis: {st.session_state.ai_insights_analysis_type}"
    )

    st.markdown(
        st.session_state.ai_data_insights
    )

    # Download TXT report
    st.download_button(
        "📥 Download AI Insights Report (TXT)",
        data=st.session_state.ai_data_insights,
        file_name="AI_Data_Insights_Report.txt",
        mime="text/plain",
        use_container_width=True
    )

    # Download Markdown report
    st.download_button(
        "📥 Download AI Insights Report (Markdown)",
        data=st.session_state.ai_data_insights,
        file_name="AI_Data_Insights_Report.md",
        mime="text/markdown",
        use_container_width=True
    )


# --------------------------------------------------
# PRIVACY NOTICE
# --------------------------------------------------

st.divider()

st.info(
    "Privacy notice: Dataset column names, statistical summaries "
    "and selected categorical values are sent to Google Gemini "
    "when AI analysis is requested. Avoid uploading confidential "
    "or sensitive information."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "AI-Powered Business Intelligence and Data Insights"
)
