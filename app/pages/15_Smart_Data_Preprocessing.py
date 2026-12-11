
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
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
# PAGE HEADER
# --------------------------------------------------

st.title("⚙️ Smart Data Preprocessing")

st.write(
    "Prepare datasets for machine learning with automated "
    "data cleaning, missing-value treatment, categorical "
    "encoding, feature scaling and train/test splitting."
)

st.divider()


# --------------------------------------------------
# CENTRAL DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning(
        "No dataset available. Please upload a CSV or Excel "
        "file on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")


# --------------------------------------------------
# DATASET CHANGE DETECTION
# --------------------------------------------------

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df,
        index=True
    ).values.tobytes()
).hexdigest()

if st.session_state.preprocessing_dataset_hash != dataset_hash:

    st.session_state.preprocessing_train = None
    st.session_state.preprocessing_test = None
    st.session_state.preprocessing_features = []
    st.session_state.preprocessing_target = None
    st.session_state.preprocessing_done = False
    st.session_state.preprocessing_report = {}
    st.session_state.preprocessing_dataset_hash = dataset_hash


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric(
    "Missing Values",
    f"{df.isna().sum().sum():,}"
)
col4.metric(
    "Duplicate Rows",
    f"{df.duplicated().sum():,}"
)

with st.expander("📋 Preview Original Dataset"):

    st.dataframe(
        df.head(15),
        use_container_width=True,
        hide_index=True
    )

with st.expander("🔍 Column Information"):

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# MACHINE LEARNING SETTINGS
# --------------------------------------------------

st.divider()

st.subheader("🎯 Machine Learning Settings")

target_column = st.selectbox(
    "Select Target Column",
    df.columns.tolist()
)

feature_candidates = [
    column
    for column in df.columns
    if column != target_column
]

selected_features = st.multiselect(
    "Select Input Features",
    feature_candidates,
    default=feature_candidates
)

col1, col2 = st.columns(2)

with col1:

    test_size = st.slider(
        "Test Data Percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

with col2:

    random_state = st.number_input(
        "Random State",
        min_value=0,
        max_value=10000,
        value=42,
        step=1
    )


# --------------------------------------------------
# PREPROCESSING OPTIONS
# --------------------------------------------------

st.divider()

st.subheader("🧹 Preprocessing Configuration")

col1, col2 = st.columns(2)

with col1:

    missing_method = st.selectbox(
        "Missing Value Strategy",
        [
            "Median for numeric and mode for categorical",
            "Mean for numeric and mode for categorical",
            "Remove rows with missing values"
        ]
    )

    scaling_method = st.selectbox(
        "Numerical Scaling",
        [
            "StandardScaler",
            "MinMaxScaler",
            "No Scaling"
        ]
    )

with col2:

    encoding_method = st.selectbox(
        "Categorical Encoding",
        [
            "One-Hot Encoding"
        ]
    )

    handle_outliers = st.selectbox(
        "Outlier Handling",
        [
            "Keep original values",
            "Apply IQR capping to numeric features"
        ]
    )

st.info(
    "Preprocessing is fitted only on training data. "
    "The target column is kept separate from input features "
    "to help prevent data leakage."
)


# --------------------------------------------------
# RUN PREPROCESSING
# --------------------------------------------------

if st.button(
    "🚀 Process Dataset",
    type="primary",
    use_container_width=True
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

            # Remove rows with missing target
            working_df = working_df.dropna(
                subset=[target_column]
            )

            # Optional missing row removal
            if missing_method == "Remove rows with missing values":

                working_df = working_df.dropna()

            if len(working_df) < 5:

                st.error(
                    "Not enough rows remain after missing-value removal."
                )
                st.stop()

            # Check target validity
            if working_df[target_column].nunique() < 2:

                st.error(
                    "The target must contain at least two "
                    "different values."
                )
                st.stop()

            X = working_df[selected_features].copy()
            y = working_df[target_column].copy()

            # Detect numeric and categorical columns
            numeric_features = X.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_features = X.select_dtypes(
                exclude=np.number
            ).columns.tolist()

            # Remove constant columns
            constant_columns = [
                column
                for column in X.columns
                if X[column].nunique(dropna=True) <= 1
            ]

            X = X.drop(
                columns=constant_columns
            )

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
                st.stop()

            # Split before fitting preprocessing
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size / 100,
                random_state=int(random_state)
            )

            transformers = []

            # Numeric preprocessing
            if numeric_features:

                numeric_steps = []

                if handle_outliers == (
                    "Apply IQR capping to numeric features"
                ):

                    # Learn IQR limits from training data only
                    class IQRCapper:

                        def fit(self, data, y=None):

                            data = pd.DataFrame(data)

                            q1 = data.quantile(0.25)
                            q3 = data.quantile(0.75)

                            iqr = q3 - q1

                            self.lower_ = q1 - 1.5 * iqr
                            self.upper_ = q3 + 1.5 * iqr

                            return self

                        def transform(self, data):

                            data = pd.DataFrame(data)

                            return data.clip(
                                lower=self.lower_,
                                upper=self.upper_,
                                axis=1
                            ).values

                        def get_feature_names_out(self, input_features=None):

                            return np.asarray(
                                input_features,
                                dtype=object
                            )

                    numeric_steps.append(
                        ("outlier_capper", IQRCapper())
                    )

                if missing_method == (
                    "Mean for numeric and mode for categorical"
                ):

                    numeric_steps.append(
                        (
                            "imputer",
                            SimpleImputer(strategy="mean")
                        )
                    )

                else:

                    numeric_steps.append(
                        (
                            "imputer",
                            SimpleImputer(strategy="median")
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

                numeric_pipeline = Pipeline(numeric_steps)

                transformers.append(
                    (
                        "numeric",
                        numeric_pipeline,
                        numeric_features
                    )
                )

            # Categorical preprocessing
            if categorical_features:

                categorical_pipeline = Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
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

            # Fit on training data only
            X_train_processed = preprocessor.fit_transform(
                X_train
            )

            X_test_processed = preprocessor.transform(
                X_test
            )

            feature_names = preprocessor.get_feature_names_out()

            # Convert sparse matrices to dense arrays
            if hasattr(X_train_processed, "toarray"):
                X_train_processed = X_train_processed.toarray()

            if hasattr(X_test_processed, "toarray"):
                X_test_processed = X_test_processed.toarray()

            # Build DataFrames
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

            # Save results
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
                "missing_method": missing_method,
                "outlier_method": handle_outliers
            }

            st.success(
                "Dataset preprocessing completed successfully!"
            )

        except Exception as error:

            st.error(
                f"Preprocessing failed: {error}"
            )


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if st.session_state.preprocessing_done:

    train_df = st.session_state.preprocessing_train
    test_df = st.session_state.preprocessing_test
    report = st.session_state.preprocessing_report

    st.divider()

    st.subheader("📈 Preprocessing Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Training Rows",
        f"{len(train_df):,}"
    )

    col2.metric(
        "Testing Rows",
        f"{len(test_df):,}"
    )

    col3.metric(
        "Processed Features",
        len(st.session_state.preprocessing_features)
    )

    col4.metric(
        "Removed Rows",
        report.get("removed_rows", 0)
    )

    # Preprocessing summary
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

    # Training data
    st.subheader("🧪 Training Dataset")

    st.dataframe(
        train_df.head(15),
        use_container_width=True,
        hide_index=True
    )

    # Testing data
    st.subheader("🧪 Testing Dataset")

    st.dataframe(
        test_df.head(15),
        use_container_width=True,
        hide_index=True
    )

    # Feature names
    with st.expander("🔍 View Processed Feature Names"):

        for feature in st.session_state.preprocessing_features:
            st.write(f"- {feature}")

    # Download
    st.divider()

    st.subheader("📥 Download Processed Data")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "⬇️ Download Training Dataset",
            data=train_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="training_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "⬇️ Download Testing Dataset",
            data=test_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="testing_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )


# --------------------------------------------------
# PRIVACY AND FOOTER
# --------------------------------------------------

st.divider()

st.info(
    "Preprocessing uses a copy of your shared dataset. "
    "The original dataset remains unchanged. "
    "Scaling and encoding are fitted on training data only."
)

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Smart Machine Learning Data Preparation"
)
