
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
import hashlib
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
# SESSION STATE
# --------------------------------------------------

defaults = {
    "cleaned_dataset": None,
    "original_dataset": None,
    "cleaning_done": False,
    "converted_date_columns": [],
    "cleaning_dataset_hash": None,
    "cleaning_activity_log": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🧹 Automated Data Cleaning")

st.write(
    "Improve dataset quality with automated missing-value handling, "
    "duplicate removal, date conversion and data-quality analysis."
)

st.divider()

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning("Please upload a dataset on the Home page first.")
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

if st.session_state.cleaning_dataset_hash != dataset_hash:

    st.session_state.cleaned_dataset = None
    st.session_state.original_dataset = None
    st.session_state.cleaning_done = False
    st.session_state.converted_date_columns = []
    st.session_state.cleaning_activity_log = []
    st.session_state.cleaning_dataset_hash = dataset_hash

# --------------------------------------------------
# DATA QUALITY CALCULATIONS
# --------------------------------------------------

total_cells = df.shape[0] * df.shape[1]

missing_count = int(df.isna().sum().sum())
duplicate_count = int(df.duplicated().sum())

missing_percentage = (
    (missing_count / total_cells) * 100
    if total_cells > 0 else 0
)

duplicate_percentage = (
    (duplicate_count / len(df)) * 100
    if len(df) > 0 else 0
)

quality_score = max(
    0,
    round(
        100 - missing_percentage - duplicate_percentage,
        2
    )
)

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Quality Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{missing_count:,}")
col4.metric("Duplicate Rows", f"{duplicate_count:,}")
col5.metric("Quality Score", f"{quality_score:.1f}%")

st.progress(
    min(quality_score / 100, 1.0),
    text=f"Dataset Quality Score: {quality_score:.1f}%"
)

st.caption(
    "Quality score is a simple indicator based on missing-cell "
    "percentage and duplicate-row percentage. It is not a universal "
    "data-quality standard."
)

st.divider()

# --------------------------------------------------
# ORIGINAL DATA PREVIEW
# --------------------------------------------------

with st.expander("📋 View Original Dataset", expanded=False):

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.caption(f"Showing up to 20 of {len(df):,} records.")

# --------------------------------------------------
# DATA QUALITY REPORT
# --------------------------------------------------

st.subheader("🔍 Column-Level Data Quality Report")

quality_report = pd.DataFrame({
    "Column": df.columns.astype(str),
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isna().sum().values,
    "Missing Percentage": (
        df.isna().mean().values * 100
    ).round(2),
    "Unique Values": df.nunique(dropna=True).values
})

st.dataframe(
    quality_report,
    use_container_width=True,
    hide_index=True
)

columns_with_missing = quality_report[
    quality_report["Missing Values"] > 0
]

if not columns_with_missing.empty:

    st.subheader("📉 Missing Values by Column")

    missing_chart = px.bar(
        columns_with_missing.sort_values(
            "Missing Percentage",
            ascending=True
        ),
        x="Missing Percentage",
        y="Column",
        orientation="h",
        title="Missing Data Distribution",
        template="plotly_dark",
        color="Missing Percentage",
        color_continuous_scale="Purples"
    )

    st.plotly_chart(
        missing_chart,
        use_container_width=True
    )

else:
    st.success("No missing values detected in the dataset.")

st.divider()

# --------------------------------------------------
# CLEANING SETTINGS
# --------------------------------------------------

st.subheader("⚙️ Configure Cleaning Operations")

st.write("Choose how the platform should process your dataset.")

missing_options = [
    "Keep missing values",
    "Remove rows with missing values",
    "Fill numeric with median and text with mode",
    "Fill numeric with mean and text with mode",
    "Fill missing values with a custom value"
]

missing_method = st.selectbox(
    "Missing Value Treatment",
    missing_options
)

custom_value = None

if missing_method == "Fill missing values with a custom value":

    custom_value = st.text_input(
        "Enter replacement value",
        value="Unknown"
    )

remove_duplicates = st.checkbox(
    "Remove duplicate rows",
    value=True
)

convert_dates = st.checkbox(
    "Automatically detect and convert date columns",
    value=True
)

st.caption(
    "Date conversion is applied only when at least 80% of "
    "the non-empty values in a column can be parsed as dates."
)

# --------------------------------------------------
# RUN CLEANING
# --------------------------------------------------

if st.button(
    "🚀 Run Automated Data Cleaning",
    type="primary",
    use_container_width=True
):

    try:

        cleaned_df = df.copy()

        activity_log = []

        initial_rows = len(cleaned_df)
        initial_missing = int(cleaned_df.isna().sum().sum())
        initial_duplicates = int(cleaned_df.duplicated().sum())

        # ------------------------------------------
        # MISSING VALUE HANDLING
        # ------------------------------------------

        if missing_method == "Remove rows with missing values":

            before_rows = len(cleaned_df)

            cleaned_df = cleaned_df.dropna()

            removed = before_rows - len(cleaned_df)

            activity_log.append(
                f"Removed {removed:,} rows containing missing values."
            )

        elif missing_method in [
            "Fill numeric with median and text with mode",
            "Fill numeric with mean and text with mode"
        ]:

            numeric_method = (
                "median"
                if "median" in missing_method
                else "mean"
            )

            for column in cleaned_df.columns:

                if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                    if cleaned_df[column].notna().any():

                        fill_value = (
                            cleaned_df[column].median()
                            if numeric_method == "median"
                            else cleaned_df[column].mean()
                        )

                        cleaned_df[column] = (
                            cleaned_df[column].fillna(fill_value)
                        )

                else:

                    modes = cleaned_df[column].mode(
                        dropna=True
                    )

                    if not modes.empty:

                        cleaned_df[column] = (
                            cleaned_df[column].fillna(modes.iloc[0])
                        )

            activity_log.append(
                f"Filled numeric missing values using {numeric_method} "
                "and text missing values using mode where available."
            )

        elif missing_method == "Fill missing values with a custom value":

            replacement = custom_value if custom_value else "Unknown"

            for column in cleaned_df.columns:

                if cleaned_df[column].isna().any():

                    if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                        try:
                            numeric_replacement = float(replacement)

                            cleaned_df[column] = (
                                cleaned_df[column].fillna(
                                    numeric_replacement
                                )
                            )

                        except ValueError:

                            activity_log.append(
                                f"Skipped numeric column {column}: "
                                "custom value is not numeric."
                            )

                    else:

                        cleaned_df[column] = (
                            cleaned_df[column].fillna(replacement)
                        )

            activity_log.append(
                f"Applied custom replacement value: {replacement}"
            )

        else:

            activity_log.append(
                "Missing values were kept unchanged."
            )

        # ------------------------------------------
        # DUPLICATE REMOVAL
        # ------------------------------------------

        if remove_duplicates:

            before_rows = len(cleaned_df)

            cleaned_df = cleaned_df.drop_duplicates()

            removed_duplicates = before_rows - len(cleaned_df)

            activity_log.append(
                f"Removed {removed_duplicates:,} duplicate rows."
            )

        else:

            activity_log.append(
                "Duplicate removal was skipped."
            )

        # ------------------------------------------
        # DATE CONVERSION
        # ------------------------------------------

        converted_columns = []

        if convert_dates:

            for column in cleaned_df.columns:

                if (
                    pd.api.types.is_object_dtype(cleaned_df[column])
                    or pd.api.types.is_string_dtype(cleaned_df[column])
                ):

                    non_empty = cleaned_df[column].dropna()

                    if non_empty.empty:
                        continue

                    try:

                        parsed_dates = pd.to_datetime(
                            cleaned_df[column],
                            errors="coerce",
                            format="mixed"
                        )

                        valid_count = int(parsed_dates.notna().sum())

                        original_count = int(
                            cleaned_df[column].notna().sum()
                        )

                        if (
                            original_count > 0
                            and valid_count / original_count >= 0.8
                        ):

                            cleaned_df[column] = parsed_dates

                            converted_columns.append(column)

                    except Exception:
                        continue

            if converted_columns:

                activity_log.append(
                    "Converted date columns: "
                    + ", ".join(converted_columns)
                )

            else:

                activity_log.append(
                    "No suitable date columns were detected."
                )

        else:

            activity_log.append(
                "Automatic date conversion was skipped."
            )

        # ------------------------------------------
        # SAVE RESULTS
        # ------------------------------------------

        st.session_state.cleaned_dataset = cleaned_df
        st.session_state.original_dataset = df.copy()
        st.session_state.cleaning_done = True
        st.session_state.converted_date_columns = converted_columns
        st.session_state.cleaning_activity_log = activity_log

        st.success("Automated data cleaning completed successfully!")

    except Exception as error:

        st.error(f"Data cleaning failed: {error}")

# --------------------------------------------------
# CLEANING RESULTS
# --------------------------------------------------

if st.session_state.cleaning_done:

    cleaned_df = st.session_state.cleaned_dataset
    original_df = st.session_state.original_dataset

    st.divider()

    st.subheader("📈 Cleaning Results")

    rows_removed = len(original_df) - len(cleaned_df)

    missing_before = int(original_df.isna().sum().sum())
    missing_after = int(cleaned_df.isna().sum().sum())

    duplicates_before = int(original_df.duplicated().sum())
    duplicates_after = int(cleaned_df.duplicated().sum())

    missing_fixed = missing_before - missing_after

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Rows Removed",
        f"{rows_removed:,}"
    )

    col2.metric(
        "Missing Values Fixed",
        f"{missing_fixed:,}",
        delta=f"{missing_fixed:,}"
    )

    col3.metric(
        "Duplicates Removed",
        f"{duplicates_before - duplicates_after:,}"
    )

    col4.metric(
        "Remaining Missing",
        f"{missing_after:,}"
    )

    # ----------------------------------------------
    # BEFORE VS AFTER
    # ----------------------------------------------

    st.subheader("📊 Before vs After Comparison")

    comparison = pd.DataFrame({
        "Metric": [
            "Total Rows",
            "Total Columns",
            "Missing Values",
            "Duplicate Rows"
        ],
        "Before Cleaning": [
            len(original_df),
            original_df.shape[1],
            missing_before,
            duplicates_before
        ],
        "After Cleaning": [
            len(cleaned_df),
            cleaned_df.shape[1],
            missing_after,
            duplicates_after
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    chart_data = pd.DataFrame({
        "Metric": [
            "Missing Values",
            "Duplicate Rows"
        ],
        "Before Cleaning": [
            missing_before,
            duplicates_before
        ],
        "After Cleaning": [
            missing_after,
            duplicates_after
        ]
    })

    chart_data = chart_data.melt(
        id_vars="Metric",
        var_name="Stage",
        value_name="Count"
    )

    comparison_chart = px.bar(
        chart_data,
        x="Metric",
        y="Count",
        color="Stage",
        barmode="group",
        title="Data Quality Improvement",
        template="plotly_dark",
        color_discrete_sequence=["#8B5CF6", "#10B981"]
    )

    st.plotly_chart(
        comparison_chart,
        use_container_width=True
    )

    # ----------------------------------------------
    # CLEANED DATASET
    # ----------------------------------------------

    st.subheader("✨ Cleaned Dataset Preview")

    st.dataframe(
        cleaned_df.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Cleaned dataset contains {len(cleaned_df):,} rows "
        f"and {cleaned_df.shape[1]:,} columns."
    )

    # ----------------------------------------------
    # CLEANING ACTIVITY REPORT
    # ----------------------------------------------

    st.subheader("📝 Cleaning Activity Report")

    for activity in st.session_state.cleaning_activity_log:

        st.markdown(f"- {activity}")

    if st.session_state.converted_date_columns:

        st.write("**Converted Date Columns:**")

        st.write(
            ", ".join(st.session_state.converted_date_columns)
        )

    # ----------------------------------------------
    # DOWNLOAD OPTIONS
    # ----------------------------------------------

    st.divider()

    st.subheader("📥 Download Cleaned Dataset")

    csv_data = cleaned_df.to_csv(
        index=False
    ).encode("utf-8")

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        cleaned_df.to_excel(
            writer,
            index=False,
            sheet_name="Cleaned Data"
        )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "⬇️ Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "⬇️ Download Cleaned Excel",
            data=excel_buffer.getvalue(),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Automated Data Cleaning. Cleaning operations use a copy "
    "of your uploaded dataset; the original shared dataset remains unchanged."
)