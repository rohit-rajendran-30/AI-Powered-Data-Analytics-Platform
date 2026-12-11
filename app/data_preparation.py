
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import hashlib
import io
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# CUSTOM TRANSFORMER
# --------------------------------------------------

class IQRCapper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        data = pd.DataFrame(X)
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        data = pd.DataFrame(X)
        return data.clip(
            lower=self.lower_,
            upper=self.upper_,
            axis=1
        ).to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "cleaned_dataset": None,
    "original_dataset": None,
    "cleaning_done": False,
    "converted_date_columns": [],
    "cleaning_dataset_hash": None,
    "cleaning_activity_log": [],
    "preprocessing_train": None,
    "preprocessing_test": None,
    "preprocessing_features": [],
    "preprocessing_target": None,
    "preprocessing_done": False,
    "preprocessing_dataset_hash": None,
    "preprocessing_report": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER AND DATASET
# --------------------------------------------------

st.title("🧹 Data Preparation")

st.write(
    "Improve dataset quality and prepare data for machine learning "
    "using automated cleaning and smart preprocessing tools."
)

st.divider()

df = get_dataset()

if df is None or df.empty:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

dataset_name = get_dataset_name()

st.success(f"Connected Dataset: {dataset_name}")

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df,
        index=True
    ).values.tobytes()
).hexdigest()

# Reset results when the uploaded dataset changes
if st.session_state.cleaning_dataset_hash != dataset_hash:

    st.session_state.cleaned_dataset = None
    st.session_state.original_dataset = None
    st.session_state.cleaning_done = False
    st.session_state.converted_date_columns = []
    st.session_state.cleaning_activity_log = []
    st.session_state.cleaning_dataset_hash = dataset_hash

if st.session_state.preprocessing_dataset_hash != dataset_hash:

    st.session_state.preprocessing_train = None
    st.session_state.preprocessing_test = None
    st.session_state.preprocessing_features = []
    st.session_state.preprocessing_target = None
    st.session_state.preprocessing_done = False
    st.session_state.preprocessing_report = {}
    st.session_state.preprocessing_dataset_hash = dataset_hash


# --------------------------------------------------
# SHARED DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isna().sum().sum():,}")
col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

st.divider()


# --------------------------------------------------
# WORKFLOW TABS
# --------------------------------------------------

cleaning_tab, preprocessing_tab = st.tabs([
    "🧹 Automated Data Cleaning",
    "⚙️ ML Preprocessing"
])


# ==================================================
# TAB 1: AUTOMATED DATA CLEANING
# ==================================================

with cleaning_tab:

    st.header("🧹 Automated Data Cleaning")

    st.write(
        "Handle missing values, remove duplicate records, "
        "detect date columns and improve dataset quality."
    )

    total_cells = df.shape[0] * df.shape[1]
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    missing_percentage = (
        missing_count / total_cells * 100
        if total_cells else 0
    )

    duplicate_percentage = (
        duplicate_count / len(df) * 100
        if len(df) else 0
    )

    quality_score = max(
        0,
        round(100 - missing_percentage - duplicate_percentage, 2)
    )

    st.subheader("📈 Dataset Quality")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Records", f"{len(df):,}")
    col2.metric("Columns", f"{df.shape[1]:,}")
    col3.metric("Missing", f"{missing_count:,}")
    col4.metric("Duplicates", f"{duplicate_count:,}")
    col5.metric("Quality Score", f"{quality_score:.1f}%")

    st.progress(
        min(quality_score / 100, 1.0),
        text=f"Dataset Quality Score: {quality_score:.1f}%"
    )

    st.caption(
        "This is a simple indicator based on missing-cell and "
        "duplicate-row percentages, not a universal quality standard."
    )

    with st.expander("📋 View Original Dataset"):
        st.dataframe(
            df.head(20),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("🔍 Column-Level Quality Report")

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

        missing_chart = px.bar(
            columns_with_missing.sort_values(
                "Missing Percentage",
                ascending=True
            ),
            x="Missing Percentage",
            y="Column",
            orientation="h",
            title="Missing Values by Column",
            template="plotly_dark",
            color="Missing Percentage",
            color_continuous_scale="Purples"
        )

        st.plotly_chart(
            missing_chart,
            use_container_width=True
        )

    else:
        st.success("No missing values detected.")

    st.divider()

    st.subheader("⚙️ Cleaning Configuration")

    missing_options = [
        "Keep missing values",
        "Remove rows with missing values",
        "Fill numeric with median and text with mode",
        "Fill numeric with mean and text with mode",
        "Fill missing values with a custom value"
    ]

    missing_method = st.selectbox(
        "Missing Value Treatment",
        missing_options,
        key="cleaning_missing_method"
    )

    custom_value = None

    if missing_method == "Fill missing values with a custom value":

        custom_value = st.text_input(
            "Enter replacement value",
            value="Unknown",
            key="cleaning_custom_value"
        )

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True,
        key="cleaning_remove_duplicates"
    )

    convert_dates = st.checkbox(
        "Automatically detect and convert date columns",
        value=True,
        key="cleaning_convert_dates"
    )

    st.caption(
        "Date conversion is applied when at least 80% of "
        "non-empty values in a column can be parsed as dates."
    )

    if st.button(
        "🚀 Run Automated Data Cleaning",
        type="primary",
        use_container_width=True,
        key="run_cleaning"
    ):

        try:

            cleaned_df = df.copy()
            activity_log = []

            if missing_method == "Remove rows with missing values":

                before_rows = len(cleaned_df)
                cleaned_df = cleaned_df.dropna()

                activity_log.append(
                    f"Removed {before_rows - len(cleaned_df):,} "
                    "rows containing missing values."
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

                        modes = cleaned_df[column].mode(dropna=True)

                        if not modes.empty:
                            cleaned_df[column] = (
                                cleaned_df[column].fillna(modes.iloc[0])
                            )

                activity_log.append(
                    f"Filled numeric values using {numeric_method} "
                    "and text values using mode where available."
                )

            elif missing_method == "Fill missing values with a custom value":

                replacement = (
                    custom_value if custom_value else "Unknown"
                )

                for column in cleaned_df.columns:

                    if cleaned_df[column].isna().any():

                        if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                            try:
                                cleaned_df[column] = (
                                    cleaned_df[column].fillna(
                                        float(replacement)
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
                activity_log.append("Missing values were kept unchanged.")

            if remove_duplicates:

                before_rows = len(cleaned_df)
                cleaned_df = cleaned_df.drop_duplicates()

                activity_log.append(
                    f"Removed {before_rows - len(cleaned_df):,} "
                    "duplicate rows."
                )

            else:
                activity_log.append("Duplicate removal was skipped.")

            converted_columns = []

            if convert_dates:

                for column in cleaned_df.columns:

                    if (
                        pd.api.types.is_object_dtype(cleaned_df[column])
                        or pd.api.types.is_string_dtype(cleaned_df[column])
                    ):

                        original_count = int(
                            cleaned_df[column].notna().sum()
                        )

                        if original_count == 0:
                            continue

                        try:

                            parsed_dates = pd.to_datetime(
                                cleaned_df[column],
                                errors="coerce",
                                format="mixed"
                            )

                            valid_count = int(parsed_dates.notna().sum())

                            if valid_count / original_count >= 0.8:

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

            st.session_state.cleaned_dataset = cleaned_df
            st.session_state.original_dataset = df.copy()
            st.session_state.cleaning_done = True
            st.session_state.converted_date_columns = converted_columns
            st.session_state.cleaning_activity_log = activity_log

            st.success("Data cleaning completed successfully!")

        except Exception as error:
            st.error(f"Data cleaning failed: {error}")

    # CLEANING RESULTS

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

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows Removed", f"{rows_removed:,}")
        col2.metric(
            "Missing Values Fixed",
            f"{missing_before - missing_after:,}"
        )
        col3.metric(
            "Duplicates Removed",
            f"{duplicates_before - duplicates_after:,}"
        )
        col4.metric("Remaining Missing", f"{missing_after:,}")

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
            "Metric": ["Missing Values", "Duplicate Rows"],
            "Before Cleaning": [missing_before, duplicates_before],
            "After Cleaning": [missing_after, duplicates_after]
        }).melt(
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

        st.subheader("✨ Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(20),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Cleaned dataset: {len(cleaned_df):,} rows "
            f"and {cleaned_df.shape[1]:,} columns."
        )

        st.subheader("📝 Cleaning Activity Report")

        for activity in st.session_state.cleaning_activity_log:
            st.markdown(f"- {activity}")

        if st.session_state.converted_date_columns:
            st.write("**Converted Date Columns:**")
            st.write(
                ", ".join(st.session_state.converted_date_columns)
            )

        st.divider()
        st.subheader("📥 Download Cleaned Dataset")

        csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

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


# ==================================================
# TAB 2: MACHINE LEARNING PREPROCESSING
# ==================================================

with preprocessing_tab:

    st.header("⚙️ Smart ML Preprocessing")

    st.write(
        "Prepare machine learning datasets with feature selection, "
        "missing-value treatment, categorical encoding, scaling, "
        "outlier handling and train/test splitting."
    )

    with st.expander("📋 Preview Original Dataset"):

        st.dataframe(
            df.head(15),
            use_container_width=True,
            hide_index=True
        )

    with st.expander("🔍 Column Information"):

        column_info = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique(dropna=True).values
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

    st.divider()
    st.subheader("🎯 Machine Learning Settings")

    target_column = st.selectbox(
        "Select Target Column",
        df.columns.tolist(),
        key="preprocessing_target_select"
    )

    feature_candidates = [
        column for column in df.columns
        if column != target_column
    ]

    selected_features = st.multiselect(
        "Select Input Features",
        feature_candidates,
        default=feature_candidates,
        key="preprocessing_feature_select"
    )

    col1, col2 = st.columns(2)

    with col1:

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="preprocessing_test_size"
        )

    with col2:

        random_state = st.number_input(
            "Random State",
            min_value=0,
            max_value=10000,
            value=42,
            step=1,
            key="preprocessing_random_state"
        )

    st.divider()
    st.subheader("🧹 Preprocessing Configuration")

    col1, col2 = st.columns(2)

    with col1:

        ml_missing_method = st.selectbox(
            "Missing Value Strategy",
            [
                "Median for numeric and mode for categorical",
                "Mean for numeric and mode for categorical",
                "Remove rows with missing values"
            ],
            key="ml_missing_method"
        )

        scaling_method = st.selectbox(
            "Numerical Scaling",
            [
                "StandardScaler",
                "MinMaxScaler",
                "No Scaling"
            ],
            key="ml_scaling_method"
        )

    with col2:

        st.selectbox(
            "Categorical Encoding",
            ["One-Hot Encoding"],
            key="ml_encoding_method"
        )

        handle_outliers = st.selectbox(
            "Outlier Handling",
            [
                "Keep original values",
                "Apply IQR capping to numeric features"
            ],
            key="ml_outlier_method"
        )

    st.info(
        "Preprocessing is fitted only on training data. "
        "The target column remains separate from input features "
        "to help prevent data leakage."
    )

    if st.button(
        "🚀 Process Dataset",
        type="primary",
        use_container_width=True,
        key="run_preprocessing"
    ):

        if len(df) < 5:
            st.error("Please use a dataset with at least 5 rows.")

        elif not selected_features:
            st.error("Please select at least one input feature.")

        elif df[target_column].isna().all():
            st.error(
                "The selected target column contains only missing values."
            )

        else:

            try:

                working_df = df[
                    selected_features + [target_column]
                ].copy()

                original_rows = len(working_df)
                original_missing = int(
                    working_df.isna().sum().sum()
                )

                # Remove missing target values
                working_df = working_df.dropna(
                    subset=[target_column]
                )

                if ml_missing_method == "Remove rows with missing values":
                    working_df = working_df.dropna()

                if len(working_df) < 5:
                    st.error(
                        "Not enough rows remain after missing-value removal."
                    )

                elif working_df[target_column].nunique() < 2:
                    st.error(
                        "The target must contain at least two different values."
                    )

                else:

                    X = working_df[selected_features].copy()
                    y = working_df[target_column].copy()

                    numeric_features = X.select_dtypes(
                        include=np.number
                    ).columns.tolist()

                    categorical_features = X.select_dtypes(
                        exclude=np.number
                    ).columns.tolist()

                    constant_columns = [
                        column for column in X.columns
                        if X[column].nunique(dropna=True) <= 1
                    ]

                    X = X.drop(columns=constant_columns)

                    numeric_features = [
                        column for column in numeric_features
                        if column not in constant_columns
                    ]

                    categorical_features = [
                        column for column in categorical_features
                        if column not in constant_columns
                    ]

                    if X.shape[1] == 0:
                        st.error(
                            "All selected input features are constant "
                            "or unavailable."
                        )

                    else:

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size / 100,
                            random_state=int(random_state)
                        )

                        transformers = []

                        # Numeric pipeline
                        if numeric_features:

                            numeric_steps = []

                            if handle_outliers == (
                                "Apply IQR capping to numeric features"
                            ):
                                numeric_steps.append(
                                    ("outlier_capper", IQRCapper())
                                )

                            strategy = (
                                "mean"
                                if "Mean" in ml_missing_method
                                else "median"
                            )

                            numeric_steps.append(
                                (
                                    "imputer",
                                    SimpleImputer(strategy=strategy)
                                )
                            )

                            if scaling_method == "StandardScaler":
                                numeric_steps.append(
                                    ("scaler", StandardScaler())
                                )

                            elif scaling_method == "MinMaxScaler":
                                numeric_steps.append(
                                    ("scaler", MinMaxScaler())
                                )

                            transformers.append(
                                (
                                    "numeric",
                                    Pipeline(numeric_steps),
                                    numeric_features
                                )
                            )

                        # Categorical pipeline
                        if categorical_features:

                            categorical_pipeline = Pipeline([
                                (
                                    "imputer",
                                    SimpleImputer(
                                        strategy="most_frequent"
                                    )
                                ),
                                (
                                    "encoder",
                                    OneHotEncoder(
                                        handle_unknown="ignore"
                                    )
                                )
                            ])

                            transformers.append(
                                (
                                    "categorical",
                                    categorical_pipeline,
                                    categorical_features
                                )
                            )

                        preprocessor = ColumnTransformer(
                            transformers=transformers
                        )

                        X_train_processed = preprocessor.fit_transform(
                            X_train
                        )

                        X_test_processed = preprocessor.transform(
                            X_test
                        )

                        feature_names = (
                            preprocessor.get_feature_names_out()
                        )

                        if hasattr(X_train_processed, "toarray"):
                            X_train_processed = (
                                X_train_processed.toarray()
                            )

                        if hasattr(X_test_processed, "toarray"):
                            X_test_processed = (
                                X_test_processed.toarray()
                            )

                        X_train_df = pd.DataFrame(
                            X_train_processed,
                            columns=feature_names,
                            index=X_train.index
                        )

                        X_test_df = pd.DataFrame(
                            X_test_processed,
                            columns=feature_names,
                            index=X_test.index
                        )

                        train_df = X_train_df.copy()
                        train_df[target_column] = y_train

                        test_df = X_test_df.copy()
                        test_df[target_column] = y_test

                        st.session_state.preprocessing_train = train_df
                        st.session_state.preprocessing_test = test_df
                        st.session_state.preprocessing_features = list(
                            feature_names
                        )
                        st.session_state.preprocessing_target = target_column
                        st.session_state.preprocessing_done = True

                        st.session_state.preprocessing_report = {
                            "original_rows": original_rows,
                            "processed_rows": len(working_df),
                            "original_missing": original_missing,
                            "removed_rows": original_rows - len(working_df),
                            "numeric_features": len(numeric_features),
                            "categorical_features": len(categorical_features),
                            "removed_constant_columns": constant_columns,
                            "scaling_method": scaling_method,
                            "missing_method": ml_missing_method,
                            "outlier_method": handle_outliers
                        }

                        st.success(
                            "Machine learning preprocessing completed!"
                        )

            except Exception as error:
                st.error(f"Preprocessing failed: {error}")

    # PREPROCESSING RESULTS

    if st.session_state.preprocessing_done:

        train_df = st.session_state.preprocessing_train
        test_df = st.session_state.preprocessing_test
        report = st.session_state.preprocessing_report

        st.divider()
        st.subheader("📈 Preprocessing Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Training Rows", f"{len(train_df):,}")
        col2.metric("Testing Rows", f"{len(test_df):,}")
        col3.metric(
            "Processed Features",
            len(st.session_state.preprocessing_features)
        )
        col4.metric("Removed Rows", report.get("removed_rows", 0))

        st.subheader("🧾 Preprocessing Summary")

        summary_df = pd.DataFrame({
            "Setting": [
                "Target Column",
                "Numeric Features",
                "Categorical Features",
                "Missing Value Strategy",
                "Scaling Method",
                "Outlier Handling",
                "Rows Before Processing",
                "Rows After Processing"
            ],
            "Result": [
                st.session_state.preprocessing_target,
                report.get("numeric_features"),
                report.get("categorical_features"),
                report.get("missing_method"),
                report.get("scaling_method"),
                report.get("outlier_method"),
                report.get("original_rows"),
                report.get("processed_rows")
            ]
        })

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        if report.get("removed_constant_columns"):
            st.warning(
                "Constant columns removed: "
                + ", ".join(report["removed_constant_columns"])
            )

        st.subheader("🧪 Training Dataset")

        st.dataframe(
            train_df.head(15),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("🧪 Testing Dataset")

        st.dataframe(
            test_df.head(15),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("🔍 View Processed Feature Names"):
            for feature in st.session_state.preprocessing_features:
                st.write(f"- {feature}")

        st.divider()
        st.subheader("📥 Download Processed Data")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "⬇️ Download Training Dataset",
                data=train_df.to_csv(index=False).encode("utf-8"),
                file_name="training_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col2:
            st.download_button(
                "⬇️ Download Testing Dataset",
                data=test_df.to_csv(index=False).encode("utf-8"),
                file_name="testing_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.divider()

    st.info(
        "Preprocessing uses a copy of your shared dataset. "
        "The original dataset remains unchanged. "
        "Scaling and encoding are fitted on training data only."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | Data Preparation"
)
