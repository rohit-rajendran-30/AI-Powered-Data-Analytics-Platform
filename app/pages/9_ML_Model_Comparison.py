
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🧠 Automated ML Model Comparison")

st.caption(
    "Train, evaluate and compare multiple machine learning "
    "algorithms to identify the best-performing model."
)


# --------------------------------------------------
# GET SHARED DATASET
# --------------------------------------------------

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Upload a CSV or Excel file "
        "on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")


# --------------------------------------------------
# DATASET IDENTIFICATION
# --------------------------------------------------

dataset_id = (
    get_dataset_name(),
    len(df),
    tuple(df.columns),
    tuple(df.dtypes.astype(str))
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "ml_results" not in st.session_state:
    st.session_state.ml_results = None

if st.session_state.get("ml_dataset_id") != dataset_id:
    st.session_state.ml_results = None
    st.session_state.ml_dataset_id = dataset_id


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{len(df.columns):,}")
col3.metric(
    "Missing Values",
    f"{int(df.isnull().sum().sum()):,}"
)
col4.metric(
    "Duplicate Rows",
    f"{int(df.duplicated().sum()):,}"
)

with st.expander("📋 Preview Dataset"):
    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

st.divider()
st.subheader("⚙️ Model Configuration")

col1, col2 = st.columns(2)

with col1:
    target_column = st.selectbox(
        "Select Target Column",
        options=df.columns.tolist()
    )

with col2:
    task_type = st.selectbox(
        "Select ML Task",
        options=["Regression", "Classification"]
    )

feature_candidates = [
    col for col in df.columns
    if col != target_column
]

# Exclude common identifier columns from the default selection.
# Users can still select them manually if needed.
default_features = [
    col for col in feature_candidates
    if "id" not in col.lower().replace(" ", "")
]

if not default_features:
    default_features = feature_candidates

selected_features = st.multiselect(
    "Select Input Features",
    options=feature_candidates,
    default=default_features,
    help="Choose the columns the models will use for prediction."
)

test_size = st.slider(
    "Test Data Percentage",
    min_value=10,
    max_value=40,
    value=20
)

st.info(
    "Regression predicts numerical values such as Sales or Profit. "
    "Classification predicts categories such as customer segments "
    "or product types."
)

st.caption(
    "Identifier columns are excluded from the default feature selection "
    "to reduce the risk of misleading model performance."
)


# --------------------------------------------------
# TRAIN AND COMPARE MODELS
# --------------------------------------------------

if st.button(
    "🚀 Train and Compare Models",
    type="primary",
    use_container_width=True
):

    st.session_state.ml_results = None

    try:

        if not selected_features:
            st.error("Please select at least one input feature.")
            st.stop()

        data = df[
            selected_features + [target_column]
        ].copy()

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        data = data.dropna(
            subset=[target_column]
        )

        if task_type == "Regression":

            data[target_column] = pd.to_numeric(
                data[target_column],
                errors="coerce"
            )

            data = data.dropna(
                subset=[target_column]
            )

        if len(data) < 20:
            st.error(
                "At least 20 valid records are required "
                "for model training."
            )
            st.stop()

        X = data[selected_features].copy()
        y = data[target_column].copy()

        if X.shape[1] == 0:
            st.error("No input features are available.")
            st.stop()

        if task_type == "Regression":

            if y.nunique() < 2:
                st.error(
                    "Regression requires at least two "
                    "different target values."
                )
                st.stop()

        else:

            if y.nunique() < 2:
                st.error(
                    "Classification requires at least "
                    "two different target classes."
                )
                st.stop()

            if y.nunique() > 50:
                st.error(
                    "More than 50 target classes were found. "
                    "Please check whether classification is suitable."
                )
                st.stop()

        # ------------------------------------------
        # PREPARE FEATURE TYPES
        # ------------------------------------------

        for column in X.columns:

            if pd.api.types.is_datetime64_any_dtype(X[column]):
                X[column] = X[column].astype(str)

            elif X[column].dtype == "object":
                X[column] = X[column].astype("string").fillna(
                    "__MISSING__"
                ).astype(str)

        numeric_features = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_features = [
            col for col in X.columns
            if col not in numeric_features
        ]

        # ------------------------------------------
        # PREPROCESSING
        # ------------------------------------------

        transformers = []

        if numeric_features:

            numeric_transformer = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            transformers.append(
                (
                    "numeric",
                    numeric_transformer,
                    numeric_features
                )
            )

        if categorical_features:

            categorical_transformer = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]
            )

            transformers.append(
                (
                    "categorical",
                    categorical_transformer,
                    categorical_features
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        # ------------------------------------------
        # TRAIN TEST SPLIT
        # ------------------------------------------

        stratify_data = None

        if task_type == "Classification":

            class_counts = y.value_counts()
            number_of_classes = len(class_counts)

            test_records = int(
                np.ceil(len(y) * test_size / 100)
            )

            train_records = len(y) - test_records

            if (
                class_counts.min() >= 2
                and test_records >= number_of_classes
                and train_records >= number_of_classes
            ):
                stratify_data = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=42,
            stratify=stratify_data
        )

        # ------------------------------------------
        # SELECT MODELS
        # ------------------------------------------

        if task_type == "Classification":

            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000
                ),
                "Decision Tree": DecisionTreeClassifier(
                    random_state=42
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),
                "Gradient Boosting": GradientBoostingClassifier(
                    random_state=42
                )
            }

        else:

            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(
                    random_state=42
                ),
                "Random Forest": RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),
                "Gradient Boosting": GradientBoostingRegressor(
                    random_state=42
                )
            }

        # ------------------------------------------
        # MODEL TRAINING
        # ------------------------------------------

        results = []
        trained_models = {}

        st.divider()
        st.subheader("⏳ Model Training Progress")

        progress = st.progress(0)

        status_text = st.empty()

        for index, (name, algorithm) in enumerate(models.items()):

            status_text.write(
                f"Training {name}..."
            )

            try:

                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", preprocessor),
                        ("model", algorithm)
                    ]
                )

                start_time = time.perf_counter()

                pipeline.fit(X_train, y_train)

                predictions = pipeline.predict(X_test)

                training_time = time.perf_counter() - start_time

                if task_type == "Classification":

                    accuracy = accuracy_score(
                        y_test,
                        predictions
                    )

                    precision = precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )

                    recall = recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )

                    f1 = f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )

                    results.append({
                        "Model": name,
                        "Accuracy (%)": round(accuracy * 100, 2),
                        "Precision (%)": round(precision * 100, 2),
                        "Recall (%)": round(recall * 100, 2),
                        "F1 Score (%)": round(f1 * 100, 2),
                        "Training Time (s)": round(training_time, 3),
                        "Status": "Successful"
                    })

                else:

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )

                    rmse = np.sqrt(
                        mean_squared_error(
                            y_test,
                            predictions
                        )
                    )

                    r2 = r2_score(
                        y_test,
                        predictions
                    )

                    results.append({
                        "Model": name,
                        "R2 Score": round(r2, 4),
                        "MAE": round(mae, 4),
                        "RMSE": round(rmse, 4),
                        "Training Time (s)": round(training_time, 3),
                        "Status": "Successful"
                    })

                trained_models[name] = pipeline

            except Exception as model_error:

                st.warning(
                    f"{name} failed: {model_error}"
                )

            progress.progress(
                (index + 1) / len(models)
            )

        status_text.success("Model training completed!")

        results_df = pd.DataFrame(results)

        if results_df.empty:
            st.error(
                "All models failed. Please check your dataset "
                "and selected features."
            )
            st.stop()

        # ------------------------------------------
        # IDENTIFY BEST MODEL
        # ------------------------------------------

        if task_type == "Classification":

            best_row = results_df.loc[
                results_df["F1 Score (%)"].idxmax()
            ]

            best_metric = best_row["F1 Score (%)"]
            metric_name = "Weighted F1 Score"

        else:

            best_row = results_df.loc[
                results_df["R2 Score"].idxmax()
            ]

            best_metric = best_row["R2 Score"]
            metric_name = "R² Score"

        best_model_name = best_row["Model"]

        # ------------------------------------------
        # SAVE RESULTS
        # ------------------------------------------

        st.session_state.ml_results = {
            "results": results_df,
            "best_model": best_model_name,
            "best_metric": best_metric,
            "metric_name": metric_name,
            "task_type": task_type,
            "models": trained_models,
            "features": selected_features.copy(),
            "target": target_column,
            "dataset_id": dataset_id,
            "train_records": len(X_train),
            "test_records": len(X_test)
        }

    except Exception as e:

        st.error(
            f"Model training failed: {e}"
        )


# --------------------------------------------------
# DISPLAY MODEL RESULTS
# --------------------------------------------------

saved = st.session_state.ml_results

if saved is not None and saved["dataset_id"] == dataset_id:

    results_df = saved["results"]

    st.divider()
    st.subheader("🏆 Model Comparison Results")

    # ----------------------------------------------
    # BEST MODEL KPIs
    # ----------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Best Model",
        saved["best_model"]
    )

    col2.metric(
        saved["metric_name"],
        saved["best_metric"]
    )

    col3.metric(
        "Training Records",
        f"{saved['train_records']:,}"
    )

    col4.metric(
        "Testing Records",
        f"{saved['test_records']:,}"
    )

    st.success(
        f"Best performing model: {saved['best_model']}"
    )

    # ----------------------------------------------
    # PERFORMANCE TABLE
    # ----------------------------------------------

    st.subheader("📋 Detailed Performance Metrics")

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # PERFORMANCE CHART
    # ----------------------------------------------

    st.divider()
    st.subheader("📊 Model Performance Comparison")

    if saved["task_type"] == "Classification":

        metric_options = [
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1 Score (%)"
        ]

        selected_metric = st.selectbox(
            "Choose performance metric",
            metric_options
        )

        fig = px.bar(
            results_df,
            x="Model",
            y=selected_metric,
            color="Model",
            text=selected_metric,
            title=f"Model Comparison - {selected_metric}",
            template="plotly_dark"
        )

        fig.update_layout(
            yaxis_title=selected_metric,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        chart_metric = st.selectbox(
            "Choose regression metric",
            ["R2 Score", "MAE", "RMSE"]
        )

        fig = px.bar(
            results_df,
            x="Model",
            y=chart_metric,
            color="Model",
            text=chart_metric,
            title=f"Model Comparison - {chart_metric}",
            template="plotly_dark"
        )

        fig.update_layout(
            yaxis_title=chart_metric,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ----------------------------------------------
    # TRAINING TIME COMPARISON
    # ----------------------------------------------

    st.divider()
    st.subheader("⏱️ Training Time Comparison")

    time_chart = px.bar(
        results_df,
        x="Model",
        y="Training Time (s)",
        color="Model",
        text="Training Time (s)",
        title="Model Training Time",
        template="plotly_dark"
    )

    time_chart.update_layout(
        showlegend=False,
        yaxis_title="Training Time (seconds)"
    )

    st.plotly_chart(
        time_chart,
        use_container_width=True
    )

    # ----------------------------------------------
    # BEST MODEL INFORMATION
    # ----------------------------------------------

    with st.expander("🏅 Best Model Details"):

        st.write(
            f"**Algorithm:** {saved['best_model']}"
        )

        st.write(
            f"**Prediction Task:** {saved['task_type']}"
        )

        st.write(
            f"**Target Column:** {saved['target']}"
        )

        st.write(
            f"**Input Features:** {', '.join(saved['features'])}"
        )

        st.write(
            f"**Selection Metric:** {saved['metric_name']}"
        )

    # ----------------------------------------------
    # DOWNLOAD RESULTS
    # ----------------------------------------------

    st.divider()
    st.subheader("⬇️ Export Model Comparison")

    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Model Comparison CSV",
        data=csv_data,
        file_name="ml_model_comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

    # ----------------------------------------------
    # MODEL EVALUATION NOTE
    # ----------------------------------------------

    st.info(
        "Models are evaluated using a held-out test dataset. "
        "Classification uses weighted F1 score to identify the "
        "best model. Regression uses R² score. A negative R² "
        "means the model performs worse than a simple mean-based "
        "baseline. Results may vary on unseen real-world data."
    )

else:

    st.info(
        "Configure your target and input features, then click "
        "**Train and Compare Models** to begin."
    )
