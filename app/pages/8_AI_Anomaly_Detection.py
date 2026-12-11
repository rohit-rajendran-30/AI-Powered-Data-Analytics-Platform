
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import hashlib
import sys
from pathlib import Path
from sklearn.ensemble import IsolationForest
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🔍 AI-Powered Anomaly Detection")
st.caption(
    "Identify unusual transactions, suspicious patterns, "
    "profit variations and potential business risks."
)

# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

try:
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )
except Exception:
    client = None

# --------------------------------------------------
# SHARED DATASET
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

file_id = hashlib.sha256(
    pd.util.hash_pandas_object(
        df, index=True
    ).values.tobytes()
).hexdigest()

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "anomaly_results" not in st.session_state:
    st.session_state.anomaly_results = None

if "anomaly_explanation" not in st.session_state:
    st.session_state.anomaly_explanation = None

if st.session_state.get("anomaly_file_id") != file_id:
    st.session_state.anomaly_results = None
    st.session_state.anomaly_explanation = None
    st.session_state.anomaly_file_id = file_id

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
# NUMERICAL FEATURE SELECTION
# --------------------------------------------------

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_columns) < 2:
    st.error(
        "Your dataset must contain at least "
        "two numerical columns."
    )
    st.stop()

# --------------------------------------------------
# DETECTION SETTINGS
# --------------------------------------------------

st.divider()
st.subheader("⚙️ Detection Settings")

col1, col2 = st.columns(2)

with col1:
    selected_features = st.multiselect(
        "Select numerical features",
        options=numeric_columns,
        default=numeric_columns[:min(4, len(numeric_columns))],
        key="selected_anomaly_features"
    )

with col2:
    contamination = st.slider(
        "Expected anomaly proportion (%)",
        min_value=1,
        max_value=20,
        value=5,
        key="anomaly_contamination"
    )

st.caption(
    "Isolation Forest estimates unusual records based on the "
    "selected numerical features. The contamination setting "
    "controls the expected proportion of anomalies."
)

# --------------------------------------------------
# DETECT ANOMALIES
# --------------------------------------------------

if st.button(
    "🔍 Run Anomaly Detection",
    type="primary",
    use_container_width=True
):

    if len(selected_features) < 2:
        st.warning("Please select at least two numerical features.")

    else:

        feature_data = df[selected_features].copy()

        for column in selected_features:
            feature_data[column] = pd.to_numeric(
                feature_data[column],
                errors="coerce"
            )

        feature_data = feature_data.replace(
            [np.inf, -np.inf], np.nan
        )

        valid_mask = feature_data.notna().all(axis=1)
        valid_data = feature_data.loc[valid_mask]

        if len(valid_data) < 10:
            st.warning(
                "At least 10 complete numerical records "
                "are required for anomaly detection."
            )

        else:

            with st.spinner(
                "🧠 Isolation Forest is analyzing your data..."
            ):

                model = IsolationForest(
                    contamination=contamination / 100,
                    random_state=42,
                    n_estimators=150
                )

                predictions = model.fit_predict(valid_data)
                scores = model.decision_function(valid_data)

                results = df.copy()

                results["Anomaly Status"] = "Not Analyzed"
                results["Anomaly Score"] = np.nan

                results.loc[
                    valid_mask, "Anomaly Status"
                ] = np.where(
                    predictions == -1,
                    "Anomaly",
                    "Normal"
                )

                results.loc[
                    valid_mask, "Anomaly Score"
                ] = scores

                st.session_state.anomaly_results = {
                    "data": results,
                    "features": selected_features.copy(),
                    "file_id": file_id,
                    "contamination": contamination
                }

                st.session_state.anomaly_explanation = None

            st.success("Anomaly detection completed successfully!")

# --------------------------------------------------
# DISPLAY DETECTION RESULTS
# --------------------------------------------------

saved = st.session_state.anomaly_results

if saved is not None and saved["file_id"] == file_id:

    results = saved["data"]
    features = saved["features"]

    anomalies = results[
        results["Anomaly Status"] == "Anomaly"
    ]

    normal_records = results[
        results["Anomaly Status"] == "Normal"
    ]

    total_analyzed = len(anomalies) + len(normal_records)
    anomaly_count = len(anomalies)
    normal_count = len(normal_records)

    anomaly_percentage = (
        anomaly_count / total_analyzed * 100
        if total_analyzed else 0
    )

    # --------------------------------------------------
    # KPI RESULTS
    # --------------------------------------------------

    st.divider()
    st.subheader("📊 Detection Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Analyzed Records",
        f"{total_analyzed:,}"
    )

    col2.metric(
        "Detected Anomalies",
        f"{anomaly_count:,}"
    )

    col3.metric(
        "Normal Records",
        f"{normal_count:,}"
    )

    col4.metric(
        "Anomaly Rate",
        f"{anomaly_percentage:.2f}%"
    )

    st.caption(
        f"Model: Isolation Forest | "
        f"Expected anomaly proportion: {saved['contamination']}%"
    )

    # --------------------------------------------------
    # ANOMALY DISTRIBUTION
    # --------------------------------------------------

    st.divider()
    st.subheader("📈 Anomaly Distribution")

    chart1, chart2 = st.columns(2)

    distribution = pd.DataFrame({
        "Status": ["Normal", "Anomaly"],
        "Records": [normal_count, anomaly_count]
    })

    with chart1:
        fig = px.pie(
            distribution,
            names="Status",
            values="Records",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Normal": "#10B981",
                "Anomaly": "#EF4444"
            },
            title="Normal vs Anomalous Records",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with chart2:
        score_data = results[
            results["Anomaly Status"].isin(
                ["Normal", "Anomaly"]
            )
        ]

        fig = px.histogram(
            score_data,
            x="Anomaly Score",
            color="Anomaly Status",
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={
                "Normal": "#10B981",
                "Anomaly": "#EF4444"
            },
            title="Anomaly Score Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.caption(
        "Lower Isolation Forest decision scores indicate records "
        "that are more unusual relative to the analyzed data."
    )

    # --------------------------------------------------
    # ANOMALY VISUALIZATION
    # --------------------------------------------------

    st.divider()
    st.subheader("🔎 Anomaly Visualization")

    col1, col2 = st.columns(2)

    with col1:
        x_feature = st.selectbox(
            "X-axis feature",
            features,
            index=0,
            key="anomaly_x_axis"
        )

    with col2:
        y_feature = st.selectbox(
            "Y-axis feature",
            features,
            index=1 if len(features) > 1 else 0,
            key="anomaly_y_axis"
        )

    plot_data = results[
        results["Anomaly Status"].isin(
            ["Normal", "Anomaly"]
        )
    ]

    fig = px.scatter(
        plot_data,
        x=x_feature,
        y=y_feature,
        color="Anomaly Status",
        hover_data=features + ["Anomaly Score"],
        color_discrete_map={
            "Normal": "#10B981",
            "Anomaly": "#EF4444"
        },
        title="Normal Records vs Detected Anomalies",
        template="plotly_dark",
        opacity=0.75
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # ANOMALY RECORDS
    # --------------------------------------------------

    st.divider()
    st.subheader("⚠️ Detected Anomaly Records")

    if anomaly_count > 0:

        st.warning(
            f"{anomaly_count:,} unusual records detected. "
            "Review these records for potential business issues."
        )

        st.dataframe(
            anomalies.sort_values(
                "Anomaly Score",
                ascending=True
            ),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success(
            "No anomalies detected with the current settings."
        )

    # --------------------------------------------------
    # FULL RESULTS
    # --------------------------------------------------

    with st.expander("📋 View Complete Detection Results"):

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------------------------

    st.divider()
    st.subheader("⬇️ Export Detection Results")

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Anomaly Detection CSV",
        data=csv_data,
        file_name="anomaly_detection_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    # --------------------------------------------------
    # GEMINI AI EXPLANATION
    # --------------------------------------------------

    st.divider()
    st.subheader("🤖 Gemini AI Anomaly Explanation")

    st.write(
        "Use Gemini to understand unusual patterns, possible "
        "business risks and areas that need investigation."
    )

    if client is None:
        st.warning(
            "Gemini API is not connected. Check your "
            ".streamlit/secrets.toml configuration."
        )

    if st.button(
        "✨ Explain Detected Anomalies",
        type="primary",
        use_container_width=True
    ):

        if client is None:
            st.error("Gemini API is not connected.")

        else:

            anomaly_sample = anomalies[
                features
            ].head(10)

            prompt = f"""
You are a professional data analyst.

Analyze these Isolation Forest anomaly detection results.

Selected features: {features}

Total analyzed records: {total_analyzed}

Detected anomalies: {anomaly_count}

Anomaly percentage: {anomaly_percentage:.2f}%

Sample unusual records:
{anomaly_sample.to_string(index=False)}

Explain using these sections:

1. Executive Summary
2. What the Detection Results Mean
3. Possible Reasons for Unusual Patterns
4. Potential Business Risks
5. Practical Recommendations
6. Suggested Next Steps

Important rules:
- Use only the supplied information.
- Do not invent facts or statistics.
- Do not claim anomalies are confirmed errors or fraud.
- Clearly distinguish observations from possibilities.
- Mention when more business context is required.
- Use simple professional language and Markdown.
"""

            with st.spinner(
                "🧠 Gemini is analyzing the detected anomalies..."
            ):

                models_to_try = [
                    "gemini-3.5-flash-lite",
                    "gemini-2.5-flash"
                ]

                explanation = None
                errors = []

                for model_name in models_to_try:

                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt
                        )

                        if response.text:
                            explanation = response.text
                            break

                    except Exception as error:
                        errors.append(
                            f"{model_name}: {str(error)}"
                        )

                if explanation:
                    st.session_state.anomaly_explanation = explanation

                else:
                    st.error(
                        "Gemini could not generate an explanation. "
                        "Please try again later."
                    )

                    if errors:
                        with st.expander("View API error details"):
                            for error in errors:
                                st.write(error)

    # --------------------------------------------------
    # PERSISTENT AI EXPLANATION
    # --------------------------------------------------

    if st.session_state.anomaly_explanation:

        st.divider()
        st.subheader("📈 AI Analysis")

        st.markdown(
            st.session_state.anomaly_explanation
        )

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "Machine Learning: Isolation Forest | "
        "AI Explanation: Google Gemini | "
        "Visualization: Plotly"
    )

    st.info(
        "Anomalies are statistically unusual records, not confirmed "
        "errors, fraud or business failures. Investigate them using "
        "additional business context."
    )

else:
    st.info(
        "Configure your detection settings and click "
        "**Run Anomaly Detection** to begin."
    )
