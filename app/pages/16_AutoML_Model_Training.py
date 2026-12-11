
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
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
    mean_squared_error,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "automl_results": None,
    "automl_models": {},
    "automl_type": None,
    "automl_dataset_hash": None,
    "automl_best_model": None,
    "automl_feature_importance": None,
    "automl_confusion_matrix": None,
    "automl_target": None,
    "automl_test_size": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🤖 AutoML Model Training")

st.write(
    "Automatically train, evaluate and compare multiple "
    "machine-learning algorithms to identify a suitable "
    "predictive model for your dataset."
)

st.divider()


# --------------------------------------------------
# CENTRAL DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning(
        "No dataset available. Please upload your CSV or Excel "
        "file on the Home page first."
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

if st.session_state.automl_dataset_hash != dataset_hash:

    st.session_state.automl_results = None
    st.session_state.automl_models = {}
    st.session_state.automl_type = None
    st.session_state.automl_best_model = None
    st.session_state.automl_feature_importance = None
    st.session_state.automl_confusion_matrix = None
    st.session_state.automl_target = None
    st.session_state.automl_test_size = None
    st.session_state.automl_dataset_hash = dataset_hash


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isna().sum().sum():,}")
col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

with st.expander("📋 Preview Dataset"):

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
# MODEL CONFIGURATION
# --------------------------------------------------

st.divider()

st.subheader("🎯 Model Configuration")

col1, col2 = st.columns(2)

with col1:
    target_column = st.selectbox(
        "Select Target Column",
        df.columns.tolist()
    )

with col2:
    prediction_type = st.selectbox(
        "Select Prediction Type",
        ["Classification", "Regression"]
    )

feature_candidates = [
    column for column in df.columns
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
        "Testing Data Percentage",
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

st.info(
    "Classification predicts categories or labels. "
    "Regression predicts numerical values."
)


# --------------------------------------------------
# TRAINING BUTTON
# --------------------------------------------------

if st.button(
    "🚀 Train and Compare Models",
    type="primary",
    use_container_width=True
):

    # Validate configuration
    if not selected_features:
        st.error("Please select at least one input feature.")
        st.stop()

    if len(df) < 10:
        st.error("Please use a dataset with at least 10 records.")
        st.stop()

    # Prepare data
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

    if len(data) < 10:
        st.error("Not enough records after removing missing targets.")
        st.stop()

    X = data[selected_features].copy()
    y = data[target_column].copy()

    if prediction_type == "Classification":

        if y.nunique() < 2 or y.nunique() > 50:
            st.error(
                "Classification requires between 2 and 50 "
                "different target categories."
            )
            st.stop()

        if y.value_counts().min() < 2:
            st.error(
                "Every classification category needs at least "
                "two records."
            )
            st.stop()

    else:

        y = pd.to_numeric(
            y,
            errors="coerce"
        )

        valid_target = y.notna()
        X = X.loc[valid_target]
        y = y.loc[valid_target]

        if len(y) < 10 or y.nunique() < 2:
            st.error(
                "Regression requires at least 10 valid records "
                "and two different numeric target values."
            )
            st.stop()

    # Remove constant columns
    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    X = X.drop(columns=constant_columns)

    if X.empty:
        st.error("All selected features are constant or unavailable.")
        st.stop()

    # Remove datetime columns
    datetime_columns = [
        column for column in X.columns
        if pd.api.types.is_datetime64_any_dtype(X[column])
    ]

    if datetime_columns:
        st.warning(
            "Datetime columns excluded: "
            + ", ".join(datetime_columns)
        )
        X = X.drop(columns=datetime_columns)

    if X.empty:
        st.error("No usable features remain.")
        st.stop()

    # Identify feature types
    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        st.error("No usable feature columns were found.")
        st.stop()

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Train-test split
    stratify_values = None

    if prediction_type == "Classification":

        class_counts = y.value_counts()

        if (
            class_counts.min() >= 2
            and int(np.ceil(len(y) * test_size / 100))
            >= len(class_counts)
            and int(np.floor(len(y) * (100 - test_size) / 100))
            >= len(class_counts)
        ):
            stratify_values = y
        else:
            st.warning(
                "Using a regular split because the dataset is "
                "too small for stratified splitting."
            )

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=int(random_state),
            stratify=stratify_values
        )

    except ValueError as error:

        st.error(f"Unable to split dataset: {error}")
        st.stop()

    # Select models
    if prediction_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(
                random_state=int(random_state)
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=int(random_state),
                n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=int(random_state)
            )
        }

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=int(random_state)
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=int(random_state),
                n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                random_state=int(random_state)
            )
        }

    # Train models
    results = []
    trained_models = {}

    progress = st.progress(0)
    status = st.empty()

    for index, (model_name, model) in enumerate(models.items()):

        status.write(f"Training {model_name}...")

        start_time = time.perf_counter()

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        try:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            training_time = time.perf_counter() - start_time

            if prediction_type == "Classification":

                results.append({
                    "Model": model_name,
                    "Accuracy": round(
                        accuracy_score(y_test, predictions), 4
                    ),
                    "Precision": round(
                        precision_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ), 4
                    ),
                    "Recall": round(
                        recall_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ), 4
                    ),
                    "F1 Score": round(
                        f1_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ), 4
                    ),
                    "Training Time (s)": round(training_time, 3)
                })

            else:

                mse = mean_squared_error(y_test, predictions)

                results.append({
                    "Model": model_name,
                    "R2 Score": round(
                        r2_score(y_test, predictions), 4
                    ),
                    "MAE": round(
                        mean_absolute_error(y_test, predictions), 4
                    ),
                    "RMSE": round(np.sqrt(mse), 4),
                    "Training Time (s)": round(training_time, 3)
                })

            trained_models[model_name] = pipeline

        except Exception as error:

            st.warning(
                f"{model_name} could not be trained: {error}"
            )

        progress.progress(
            (index + 1) / len(models)
        )

    status.empty()
    progress.empty()

    if not results:
        st.error("No models could be trained. Check your dataset.")
        st.stop()

    results_df = pd.DataFrame(results)

    # Choose best model
    if prediction_type == "Classification":
        selection_metric = "F1 Score"
    else:
        selection_metric = "R2 Score"

    best_index = results_df[selection_metric].idxmax()

    best_model_name = results_df.loc[
        best_index, "Model"
    ]

    best_model = trained_models[best_model_name]

    # Feature importance
    feature_importance_df = None

    try:

        fitted_preprocessor = best_model.named_steps["preprocessing"]
        fitted_model = best_model.named_steps["model"]

        feature_names = fitted_preprocessor.get_feature_names_out()

        if hasattr(fitted_model, "feature_importances_"):

            importance_values = fitted_model.feature_importances_

        elif hasattr(fitted_model, "coef_"):

            coefficients = np.asarray(fitted_model.coef_)

            if coefficients.ndim == 2:
                importance_values = np.mean(
                    np.abs(coefficients),
                    axis=0
                )
            else:
                importance_values = np.abs(coefficients)

        else:
            importance_values = None

        if importance_values is not None:

            feature_importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance_values
            })

            feature_importance_df = (
                feature_importance_df
                .sort_values("Importance", ascending=False)
                .head(20)
            )

    except Exception:
        feature_importance_df = None

    # Confusion matrix
    confusion_df = None

    if prediction_type == "Classification":

        best_predictions = best_model.predict(X_test)

        labels = np.unique(
            np.concatenate([
                np.asarray(y_test),
                np.asarray(best_predictions)
            ])
        )

        matrix = confusion_matrix(
            y_test,
            best_predictions,
            labels=labels
        )

        confusion_df = pd.DataFrame(
            matrix,
            index=[str(label) for label in labels],
            columns=[str(label) for label in labels]
        )

    # Save results
    st.session_state.automl_results = results_df
    st.session_state.automl_models = trained_models
    st.session_state.automl_type = prediction_type
    st.session_state.automl_best_model = best_model_name
    st.session_state.automl_feature_importance = feature_importance_df
    st.session_state.automl_confusion_matrix = confusion_df
    st.session_state.automl_target = target_column
    st.session_state.automl_test_size = test_size

    st.success("Model training and comparison completed!")


# --------------------------------------------------
# DISPLAY SAVED RESULTS
# --------------------------------------------------

if st.session_state.automl_results is not None:

    results_df = st.session_state.automl_results.copy()
    saved_type = st.session_state.automl_type

    st.divider()
    st.subheader("📊 Model Comparison")

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    best_model_name = st.session_state.automl_best_model

    if saved_type == "Classification":
        selection_metric = "F1 Score"
    else:
        selection_metric = "R2 Score"

    best_row = results_df[
        results_df["Model"] == best_model_name
    ].iloc[0]

    best_score = best_row[selection_metric]

    st.subheader("🏆 Best Performing Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Model", best_model_name)
    col2.metric(selection_metric, f"{best_score:.4f}")
    col3.metric(
        "Training Time",
        f"{best_row['Training Time (s)']:.3f} sec"
    )

    st.info(
        f"The best model is selected using {selection_metric}. "
        "Test performance does not guarantee future real-world results."
    )

    # Performance chart
    st.subheader("📈 Model Performance Comparison")

    if saved_type == "Classification":

        chart_metric = st.selectbox(
            "Choose Performance Metric",
            ["Accuracy", "Precision", "Recall", "F1 Score"],
            key="automl_classification_chart"
        )

    else:

        chart_metric = st.selectbox(
            "Choose Performance Metric",
            ["R2 Score", "MAE", "RMSE"],
            key="automl_regression_chart"
        )

    st.bar_chart(
        results_df.set_index("Model")[chart_metric]
    )

    # Feature importance
    st.divider()
    st.subheader("🔍 Feature Importance")

    importance_df = st.session_state.automl_feature_importance

    if importance_df is not None and not importance_df.empty:

        st.write(f"Feature importance for **{best_model_name}**.")

        st.bar_chart(
            importance_df.set_index("Feature")["Importance"]
        )

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Feature importance is not available for this model."
        )

    # Confusion matrix
    if saved_type == "Classification":

        st.divider()
        st.subheader("🎯 Confusion Matrix")

        confusion_df = st.session_state.automl_confusion_matrix

        if confusion_df is not None:

            st.caption(
                "Rows represent actual classes and columns "
                "represent predicted classes."
            )

            st.dataframe(
                confusion_df,
                use_container_width=True
            )

    # Downloads
    st.divider()
    st.subheader("📥 Download Model Results")

    col1, col2 = st.columns(2)

    with col1:

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Comparison CSV",
            data=csv_data,
            file_name="automl_model_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        report_lines = [
            "AI-POWERED DATA ANALYTICS PLATFORM",
            "AUTOMATED MACHINE LEARNING REPORT",
            "",
            f"Dataset: {get_dataset_name()}",
            f"Target: {st.session_state.automl_target}",
            f"Prediction Type: {saved_type}",
            f"Testing Data: {st.session_state.automl_test_size}%",
            f"Best Model: {best_model_name}",
            f"Selection Metric: {selection_metric}",
            f"Best Score: {best_score}",
            "",
            "MODEL COMPARISON",
            results_df.to_string(index=False)
        ]

        st.download_button(
            "⬇️ Download Training Report",
            data="\n".join(report_lines),
            file_name="automl_training_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    # Summary
    st.divider()
    st.subheader("🧾 Training Summary")

    st.write(
        f"""
        - **Dataset:** {get_dataset_name()}
        - **Target Column:** {st.session_state.automl_target}
        - **Prediction Type:** {saved_type}
        - **Models Successfully Trained:** {len(results_df)}
        - **Best Model:** {best_model_name}
        - **Selection Metric:** {selection_metric}
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.info(
    "AutoML trains models using a copy of your shared dataset. "
    "The original dataset remains unchanged."
)

st.caption(
    "AI-Powered Data Analytics Platform | Automated Machine Learning"
)
