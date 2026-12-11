
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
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


# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "studio_results": None,
    "studio_models": {},
    "studio_best_model": None,
    "studio_task": None,
    "studio_target": None,
    "studio_features": [],
    "studio_dataset_hash": None,
    "studio_feature_importance": None,
    "studio_confusion_matrix": None,
    "studio_test_size": None,
    "studio_prediction_history": [],
    "studio_latest_prediction": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🧠 ML Studio")

st.write(
    "Train machine learning models, compare their performance "
    "and experiment with predictions using your dataset."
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

if st.session_state.studio_dataset_hash != dataset_hash:

    for key, value in defaults.items():
        if key != "studio_dataset_hash":
            st.session_state[key] = value

    st.session_state.studio_dataset_hash = dataset_hash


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
# ML STUDIO TABS
# --------------------------------------------------

training_tab, comparison_tab, playground_tab = st.tabs([
    "🚀 AutoML Training",
    "📊 Model Comparison",
    "🎮 Prediction Playground"
])


# ==================================================
# TAB 1: AUTOML TRAINING
# ==================================================

with training_tab:

    st.subheader("🚀 Automated Model Training")

    st.write(
        "Train and evaluate multiple machine learning algorithms "
        "using a single configuration."
    )

    col1, col2 = st.columns(2)

    with col1:
        target_column = st.selectbox(
            "Select Target Column",
            df.columns.tolist(),
            key="studio_target_selector"
        )

    with col2:
        prediction_type = st.selectbox(
            "Select Prediction Type",
            ["Classification", "Regression"],
            key="studio_task_selector"
        )

    feature_candidates = [
        column for column in df.columns
        if column != target_column
    ]

    default_features = [
        column for column in feature_candidates
        if not any(
            word in column.lower().replace(" ", "")
            for word in ["id", "postal", "zip", "row"]
        )
    ]

    if not default_features:
        default_features = feature_candidates

    selected_features = st.multiselect(
        "Select Input Features",
        feature_candidates,
        default=default_features,
        key="studio_feature_selector"
    )

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider(
            "Testing Data Percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="studio_test_size_selector"
        )

    with col2:
        random_state = st.number_input(
            "Random State",
            min_value=0,
            max_value=10000,
            value=42,
            key="studio_random_state"
        )

    st.info(
        "Classification predicts categories or labels. "
        "Regression predicts numerical values."
    )

    if st.button(
        "🚀 Train and Compare Models",
        type="primary",
        use_container_width=True,
        key="studio_train_button"
    ):

        st.session_state.studio_results = None
        st.session_state.studio_models = {}
        st.session_state.studio_best_model = None
        st.session_state.studio_feature_importance = None
        st.session_state.studio_confusion_matrix = None
        st.session_state.studio_prediction_history = []
        st.session_state.studio_latest_prediction = None

        if not selected_features:
            st.error("Please select at least one input feature.")
            st.stop()

        if len(df) < 10:
            st.error("Please use a dataset with at least 10 records.")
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

        X = data[selected_features].copy()
        y = data[target_column].copy()

        if prediction_type == "Regression":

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

        else:

            y = y.astype(str)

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

        # Remove constant columns
        constant_columns = [
            column for column in X.columns
            if X[column].nunique(dropna=True) <= 1
        ]

        X = X.drop(columns=constant_columns)

        if X.empty:
            st.error(
                "All selected features are constant or unavailable."
            )
            st.stop()

        # Convert datetime columns to strings
        for column in X.columns:
            if pd.api.types.is_datetime64_any_dtype(X[column]):
                X[column] = X[column].astype(str)

        numeric_columns = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = [
            column for column in X.columns
            if column not in numeric_columns
        ]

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
                ("categorical", categorical_pipeline, categorical_columns)
            )

        if not transformers:
            st.error("No usable features were found.")
            st.stop()

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        # Train-test split
        stratify_values = None

        if prediction_type == "Classification":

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
                stratify_values = y
            else:
                st.warning(
                    "Using a regular split because the dataset "
                    "is too small for stratified splitting."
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

        # Select algorithms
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
                        "Accuracy (%)": round(
                            accuracy_score(y_test, predictions) * 100, 2
                        ),
                        "Precision (%)": round(
                            precision_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            ) * 100, 2
                        ),
                        "Recall (%)": round(
                            recall_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            ) * 100, 2
                        ),
                        "F1 Score (%)": round(
                            f1_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            ) * 100, 2
                        ),
                        "Training Time (s)": round(training_time, 3),
                        "Status": "Successful"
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
                        "Training Time (s)": round(training_time, 3),
                        "Status": "Successful"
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

        selection_metric = (
            "F1 Score (%)"
            if prediction_type == "Classification"
            else "R2 Score"
        )

        best_index = results_df[selection_metric].idxmax()
        best_model_name = results_df.loc[best_index, "Model"]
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

        # Save all trained models
        st.session_state.studio_results = results_df
        st.session_state.studio_models = trained_models
        st.session_state.studio_best_model = best_model_name
        st.session_state.studio_task = prediction_type
        st.session_state.studio_target = target_column
        st.session_state.studio_features = X.columns.tolist()
        st.session_state.studio_feature_importance = feature_importance_df
        st.session_state.studio_confusion_matrix = confusion_df
        st.session_state.studio_test_size = test_size

        st.session_state.studio_prediction_history = []
        st.session_state.studio_latest_prediction = None

        st.success("Model training completed successfully!")

    st.caption(
        "Training uses a copy of your shared dataset. "
        "The original dataset remains unchanged."
    )


# ==================================================
# TAB 2: MODEL COMPARISON
# ==================================================

with comparison_tab:

    st.subheader("📊 Model Comparison")

    results_df = st.session_state.studio_results

    if results_df is None:

        st.info(
            "Train models in the AutoML Training tab first. "
            "Your comparison results will appear here."
        )

    else:

        task = st.session_state.studio_task
        best_model_name = st.session_state.studio_best_model

        if task == "Classification":
            selection_metric = "F1 Score (%)"
        else:
            selection_metric = "R2 Score"

        best_row = results_df[
            results_df["Model"] == best_model_name
        ].iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric("Best Model", best_model_name)
        col2.metric(
            selection_metric,
            best_row[selection_metric]
        )
        col3.metric(
            "Training Time",
            f"{best_row['Training Time (s)']:.3f} sec"
        )

        st.success(
            f"Best performing model: {best_model_name}"
        )

        st.subheader("📋 Detailed Performance Metrics")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("📈 Model Performance Chart")

        if task == "Classification":

            chart_metric = st.selectbox(
                "Choose Performance Metric",
                [
                    "Accuracy (%)",
                    "Precision (%)",
                    "Recall (%)",
                    "F1 Score (%)"
                ],
                key="studio_comparison_classification_metric"
            )

        else:

            chart_metric = st.selectbox(
                "Choose Performance Metric",
                ["R2 Score", "MAE", "RMSE"],
                key="studio_comparison_regression_metric"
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

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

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

        time_chart.update_layout(showlegend=False)

        st.plotly_chart(
            time_chart,
            use_container_width=True
        )

        # Feature importance
        st.divider()
        st.subheader("🎯 Feature Importance")

        importance_df = st.session_state.studio_feature_importance

        if importance_df is not None and not importance_df.empty:

            st.write(
                f"Feature importance for **{best_model_name}**."
            )

            fig = px.bar(
                importance_df.sort_values(
                    "Importance",
                    ascending=True
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Most Influential Features",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            with st.expander("View Feature Importance Table"):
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
        if task == "Classification":

            st.divider()
            st.subheader("🎯 Confusion Matrix")

            confusion_df = st.session_state.studio_confusion_matrix

            if confusion_df is not None:

                st.caption(
                    "Rows represent actual classes. "
                    "Columns represent predicted classes."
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

            st.download_button(
                "⬇️ Download Comparison CSV",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="ml_model_comparison.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col2:

            report_lines = [
                "AI-POWERED DATA ANALYTICS PLATFORM",
                "ML STUDIO TRAINING REPORT",
                "",
                f"Dataset: {dataset_name}",
                f"Target: {st.session_state.studio_target}",
                f"Prediction Type: {task}",
                f"Testing Data: {st.session_state.studio_test_size}%",
                f"Best Model: {best_model_name}",
                f"Selection Metric: {selection_metric}",
                f"Best Score: {best_row[selection_metric]}",
                "",
                "MODEL COMPARISON",
                results_df.to_string(index=False)
            ]

            st.download_button(
                "⬇️ Download Training Report",
                data="\n".join(report_lines),
                file_name="ml_studio_training_report.txt",
                mime="text/plain",
                use_container_width=True
            )

        st.info(
            "Classification uses weighted F1 score to select the best model. "
            "Regression uses R² score. A negative R² means the model "
            "performs worse than a mean-based baseline. Test results "
            "do not guarantee future real-world performance."
        )


# ==================================================
# TAB 3: PREDICTION PLAYGROUND
# ==================================================

with playground_tab:

    st.subheader("🎮 Prediction Playground")

    trained_models = st.session_state.studio_models

    if not trained_models:

        st.info(
            "Train models in the AutoML Training tab first. "
            "Then you can experiment with new predictions here."
        )

    else:

        st.write(
            "Choose one of your trained models and enter new "
            "input values to generate a prediction."
        )

        model_names = list(trained_models.keys())

        default_model = st.session_state.studio_best_model

        selected_model_name = st.selectbox(
            "Choose Trained Model",
            model_names,
            index=model_names.index(default_model),
            key="studio_playground_model"
        )

        trained_model = trained_models[selected_model_name]
        trained_features = st.session_state.studio_features

        input_values = {}

        st.caption(
            f"Prediction target: {st.session_state.studio_target}"
        )

        with st.form("studio_prediction_form"):

            input_columns = st.columns(2)

            for index, feature in enumerate(trained_features):

                column_data = df[feature]
                container = input_columns[index % 2]

                if pd.api.types.is_numeric_dtype(column_data):

                    numeric_values = pd.to_numeric(
                        column_data,
                        errors="coerce"
                    ).replace(
                        [np.inf, -np.inf],
                        np.nan
                    ).dropna()

                    default_value = (
                        float(numeric_values.median())
                        if not numeric_values.empty
                        else 0.0
                    )

                    input_values[feature] = container.number_input(
                        feature,
                        value=default_value,
                        key=f"studio_input_{index}"
                    )

                else:

                    choices = sorted(
                        column_data.dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if choices and len(choices) <= 100:

                        input_values[feature] = container.selectbox(
                            feature,
                            choices,
                            key=f"studio_input_{index}"
                        )

                    else:

                        input_values[feature] = container.text_input(
                            feature,
                            key=f"studio_input_{index}"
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

                prediction = trained_model.predict(new_data)[0]

                prediction_result = {
                    "Prediction": str(prediction)
                }

                if st.session_state.studio_task == "Classification":

                    if hasattr(trained_model, "predict_proba"):

                        probabilities = trained_model.predict_proba(
                            new_data
                        )[0]

                        confidence = float(np.max(probabilities)) * 100

                        prediction_result["Confidence (%)"] = round(
                            confidence,
                            2
                        )

                history_item = {
                    **input_values,
                    **prediction_result
                }

                st.session_state.studio_prediction_history.append(
                    history_item
                )

                st.session_state.studio_latest_prediction = {
                    "model": selected_model_name,
                    "result": prediction_result
                }

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        # Latest prediction
        latest = st.session_state.studio_latest_prediction

        if latest is not None:

            st.divider()
            st.subheader("✅ Latest Prediction")

            st.caption(
                f"Model used: {latest['model']}"
            )

            result_columns = st.columns(
                len(latest["result"])
            )

            for index, (label, value) in enumerate(
                latest["result"].items()
            ):

                if label == "Confidence (%)":
                    result_columns[index].metric(
                        label,
                        f"{value}%"
                    )
                else:
                    result_columns[index].metric(
                        label,
                        value
                    )

        # Prediction history
        if st.session_state.studio_prediction_history:

            st.divider()
            st.subheader("📜 Prediction History")

            history_df = pd.DataFrame(
                st.session_state.studio_prediction_history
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
                    file_name="ml_prediction_history.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with col2:

                if st.button(
                    "🗑️ Clear Prediction History",
                    use_container_width=True
                ):

                    st.session_state.studio_prediction_history = []
                    st.session_state.studio_latest_prediction = None
                    st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.info(
    "ML Studio uses the shared dataset without modifying "
    "the original uploaded data."
)

st.caption(
    "AI-Powered Data Analytics Platform | ML Studio"
)
