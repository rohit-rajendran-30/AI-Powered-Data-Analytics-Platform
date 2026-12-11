
import streamlit as st
import pandas as pd
import numpy as np
import sys
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

session_defaults = {
    "playground_model": None,
    "playground_preprocessor": None,
    "playground_features": [],
    "playground_target": None,
    "playground_task": None,
    "playground_metrics": {},
    "playground_training_time": 0.0,
    "playground_feature_importance": None,
    "playground_prediction_history": [],
    "playground_dataset_name": None
}

for key, value in session_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🎮 Model Prediction Playground")

st.write(
    "Train a machine learning model using your dataset "
    "and experiment with new predictions."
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

# Reset saved model if the dataset changes.
if st.session_state.playground_dataset_name != dataset_name:
    st.session_state.playground_model = None
    st.session_state.playground_preprocessor = None
    st.session_state.playground_features = []
    st.session_state.playground_target = None
    st.session_state.playground_task = None
    st.session_state.playground_metrics = {}
    st.session_state.playground_training_time = 0.0
    st.session_state.playground_feature_importance = None
    st.session_state.playground_prediction_history = []
    st.session_state.playground_dataset_name = dataset_name


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

missing_values = int(df.isnull().sum().sum())
duplicate_rows = int(df.duplicated().sum())

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", len(df.columns))
col3.metric("Missing Values", f"{missing_values:,}")
col4.metric("Duplicate Rows", f"{duplicate_rows:,}")

st.divider()


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

st.subheader("⚙️ Model Configuration")

target_column = st.selectbox(
    "Select Target Column",
    options=df.columns.tolist()
)

prediction_type = st.radio(
    "Prediction Type",
    ["Regression", "Classification"],
    horizontal=True
)

available_features = [
    column for column in df.columns
    if column != target_column
]

default_features = [
    column for column in available_features
    if not any(
        word in column.lower()
        for word in ["id", "postal", "zip", "row"]
    )
]

if not default_features and available_features:
    default_features = available_features

selected_features = st.multiselect(
    "Select Input Features",
    options=available_features,
    default=default_features
)

test_size = st.slider(
    "Testing Data Percentage",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)

st.caption(
    "The model uses Random Forest. Select the target column "
    "and input features before training."
)


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

if st.button("🚀 Train Prediction Model", type="primary"):

    if not selected_features:
        st.error("Please select at least one input feature.")
        st.stop()

    training_data = df[selected_features + [target_column]].copy()

    # Remove rows with missing target values.
    training_data = training_data.dropna(subset=[target_column])

    # Convert target for regression.
    if prediction_type == "Regression":
        training_data[target_column] = pd.to_numeric(
            training_data[target_column],
            errors="coerce"
        )
        training_data = training_data.dropna(subset=[target_column])

    # Remove completely empty input columns.
    valid_features = [
        column for column in selected_features
        if not training_data[column].isna().all()
    ]

    if not valid_features:
        st.error("All selected input features are empty.")
        st.stop()

    X = training_data[valid_features].copy()
    y = training_data[target_column].copy()

    # Convert classification target to strings for consistency.
    if prediction_type == "Classification":
        y = y.astype(str)

        if y.nunique() < 2:
            st.error(
                "Classification requires at least two different target classes."
            )
            st.stop()

    if len(training_data) < 10:
        st.error("Please use a dataset with at least 10 valid records.")
        st.stop()

    # Identify feature types.
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        column for column in X.columns
        if column not in numeric_features
    ]

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing"
                )
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    if prediction_type == "Regression":
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Split the data.
    stratify_values = None

    if prediction_type == "Classification":
        class_counts = y.value_counts()
        test_count = int(np.ceil(len(y) * test_size / 100))
        train_count = len(y) - test_count

        if (
            class_counts.min() >= 2
            and test_count >= y.nunique()
            and train_count >= y.nunique()
        ):
            stratify_values = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=42,
            stratify=stratify_values
        )

        if len(X_train) == 0 or len(X_test) == 0:
            st.error("Not enough records for the selected test percentage.")
            st.stop()

        # Train model.
        start_time = time.time()

        pipeline.fit(X_train, y_train)

        training_time = time.time() - start_time

        predictions = pipeline.predict(X_test)

        # Calculate metrics.
        if prediction_type == "Regression":

            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))

            metrics = {
                "R² Score": round(float(r2), 4),
                "Mean Absolute Error": round(float(mae), 4),
                "Root Mean Squared Error": round(float(rmse), 4)
            }

        else:

            accuracy = accuracy_score(y_test, predictions)

            weighted_f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            metrics = {
                "Accuracy": round(float(accuracy), 4),
                "Weighted F1 Score": round(float(weighted_f1), 4)
            }

        # Feature importance.
        trained_model = pipeline.named_steps["model"]

        try:
            feature_names = (
                pipeline.named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance_values = trained_model.feature_importances_

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance_values
            }).sort_values(
                "Importance",
                ascending=False
            )

        except Exception:
            importance_df = pd.DataFrame(
                columns=["Feature", "Importance"]
            )

        # Save trained model and configuration.
        st.session_state.playground_model = pipeline
        st.session_state.playground_preprocessor = preprocessor
        st.session_state.playground_features = valid_features
        st.session_state.playground_target = target_column
        st.session_state.playground_task = prediction_type
        st.session_state.playground_metrics = metrics
        st.session_state.playground_training_time = training_time
        st.session_state.playground_feature_importance = importance_df
        st.session_state.playground_prediction_history = []

        st.success("Model trained successfully!")

    except Exception as error:
        st.error(f"Model training failed: {error}")
        st.stop()


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

if st.session_state.playground_model is not None:

    st.divider()

    st.subheader("📊 Model Performance")

    metrics = st.session_state.playground_metrics

    st.write("**Prediction Type**")
    st.write(st.session_state.playground_task)

    st.write("**Target Column**")
    st.write(st.session_state.playground_target)

    metric_columns = st.columns(len(metrics))

    for index, (metric_name, metric_value) in enumerate(metrics.items()):
        metric_columns[index].metric(
            metric_name,
            metric_value
        )

    st.metric(
        "Training Time",
        f"{st.session_state.playground_training_time:.2f} sec"
    )

    st.divider()


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

if (
    st.session_state.playground_model is not None
    and st.session_state.playground_feature_importance is not None
):

    st.subheader("🎯 Feature Importance")

    importance_df = st.session_state.playground_feature_importance

    if not importance_df.empty:

        import plotly.express as px

        top_features = importance_df.head(15).sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            top_features,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Factors Influencing Predictions",
            template="plotly_dark",
            color="Importance",
            color_continuous_scale="Purples"
        )

        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Complete Feature Importance"):
            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Feature importance is not available for this model.")

    st.divider()


# --------------------------------------------------
# PREDICTION PLAYGROUND
# --------------------------------------------------

if st.session_state.playground_model is not None:

    st.subheader("🧪 Make a New Prediction")

    st.write(
        "Enter new input values below to generate a prediction "
        "using your trained model."
    )

    trained_features = st.session_state.playground_features
    input_values = {}

    with st.form("playground_prediction_form"):

        input_columns = st.columns(2)

        for index, feature in enumerate(trained_features):

            column_data = df[feature]
            container = input_columns[index % 2]

            if pd.api.types.is_numeric_dtype(column_data):

                numeric_values = pd.to_numeric(
                    column_data,
                    errors="coerce"
                ).dropna()

                default_value = (
                    float(numeric_values.median())
                    if not numeric_values.empty
                    else 0.0
                )

                input_values[feature] = container.number_input(
                    feature,
                    value=default_value,
                    key=f"playground_input_{index}"
                )

            else:

                choices = (
                    column_data.dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                choices = sorted(choices)

                if choices and len(choices) <= 100:

                    input_values[feature] = container.selectbox(
                        feature,
                        choices,
                        key=f"playground_input_{index}"
                    )

                else:

                    input_values[feature] = container.text_input(
                        feature,
                        key=f"playground_input_{index}"
                    )

        predict_button = st.form_submit_button(
            "🔮 Generate Prediction",
            type="primary"
        )

    if predict_button:

        try:
            new_data = pd.DataFrame(
                [input_values],
                columns=trained_features
            )

            prediction = st.session_state.playground_model.predict(
                new_data
            )[0]

            prediction_result = {
                "Prediction": str(prediction)
            }

            if st.session_state.playground_task == "Classification":

                model = st.session_state.playground_model.named_steps["model"]

                if hasattr(model, "predict_proba"):

                    probabilities = (
                        st.session_state.playground_model
                        .predict_proba(new_data)[0]
                    )

                    confidence = float(np.max(probabilities)) * 100

                    prediction_result["Confidence (%)"] = round(
                        confidence,
                        2
                    )

            history_item = {
                **input_values,
                **prediction_result
            }

            st.session_state.playground_prediction_history.append(
                history_item
            )

            st.session_state.playground_latest_prediction = prediction_result

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    # Display latest prediction.
    if "playground_latest_prediction" in st.session_state:

        st.success("Prediction generated successfully!")

        latest = st.session_state.playground_latest_prediction

        result_columns = st.columns(len(latest))

        for index, (label, value) in enumerate(latest.items()):

            if label == "Confidence (%)":
                result_columns[index].metric(label, f"{value}%")
            else:
                result_columns[index].metric(label, value)

    st.divider()


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

if st.session_state.playground_prediction_history:

    st.subheader("📜 Prediction History")

    history_df = pd.DataFrame(
        st.session_state.playground_prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇️ Download Prediction History",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        if st.button(
            "🗑️ Clear Prediction History",
            use_container_width=True
        ):
            st.session_state.playground_prediction_history = []
            st.session_state.pop(
                "playground_latest_prediction",
                None
            )
            st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Machine Learning Prediction Playground"
)
