
import streamlit as st
import sys
from pathlib import Path

# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import (
    load_dataset,
    get_dataset,
    get_dataset_name,
    clear_dataset
)
# --------------------------------
# CUSTOM HOME PAGE STYLING
# --------------------------------

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #312e81, #1e1b4b);
    border: 1px solid #4338ca;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 36px;
    font-weight: 750;
    margin-bottom: 10px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.version {
    display: inline-block;
    background: #4f46e5;
    color: white;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 15px;
}

.section-heading {
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 8px;
}

.feature-card {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px;
    min-height: 215px;
    height: 100%;
}

.feature-icon {
    font-size: 32px;
    margin-bottom: 12px;
}

.feature-card h3 {
    color: #f8fafc;
    font-size: 19px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #cbd5e1;
    font-size: 14px;
    line-height: 1.6;
}

.status-panel {
    background: #102c27;
    border: 1px solid #166534;
    border-radius: 12px;
    padding: 15px 20px;
    margin-bottom: 18px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 20px 5px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# HERO SECTION
# --------------------------------

st.markdown("""
<div class="hero">
    <div class="version">VERSION 2.0 · AI ANALYTICS</div>
    <h1>📊 AI-Powered Data Analytics Platform</h1>
    <p>
        Transform raw data into meaningful insights with
        Business Intelligence, Artificial Intelligence
        and Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------
# DATASET WORKSPACE
# --------------------------------

st.markdown(
    '<div class="section-heading">📂 Dataset Workspace</div>',
    unsafe_allow_html=True
)

st.caption(
    "Upload your dataset once and access it across all 16 analytics tools."
)

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel dataset",
    type=["csv", "xlsx"],
    key="central_dataset_uploader"
)

if uploaded_file is not None:

    current_name = get_dataset_name()

    if current_name != uploaded_file.name:
        load_dataset(uploaded_file)

df = get_dataset()

if df is not None:

    st.markdown(
        f"""
        <div class="status-panel">
            <strong>🟢 Dataset Ready</strong><br>
            <span style="color:#bbf7d0;">
                {get_dataset_name()}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "📋 Total Records",
            f"{df.shape[0]:,}"
        )

    with col2:
        st.metric(
            "📊 Total Columns",
            f"{df.shape[1]:,}"
        )

    with col3:
        st.metric(
            "⚠️ Missing Values",
            f"{int(df.isnull().sum().sum()):,}"
        )

    with st.expander("👁️ Preview Dataset", expanded=True):
        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button(
            "🗑️ Remove Current Dataset",
            use_container_width=True
        ):
            clear_dataset()
            st.rerun()

    with col2:
        st.caption(
            "Your dataset is shared across all platform pages."
        )

else:

    st.info(
        "👆 Upload a CSV or Excel file to activate your analytics workspace."
    )

# --------------------------------
# PLATFORM FEATURES
# --------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">🚀 Explore Platform Capabilities</div>',
    unsafe_allow_html=True
)

st.caption(
    "Powerful tools designed to simplify data analysis and decision-making."
)

col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <h3>Business Analytics</h3>
        <p>
            Explore sales performance, profitability,
            customer segmentation, trends and
            interactive business dashboards.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤖</div>
        <h3>Artificial Intelligence</h3>
        <p>
            Interact with your data using Gemini AI,
            generate intelligent insights and discover
            business recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <h3>Machine Learning</h3>
        <p>
            Train predictive models, compare algorithms,
            detect anomalies and explore automated
            machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <strong>AI-Powered Data Analytics Platform</strong><br>
    Built with Python · Streamlit · Pandas · Scikit-learn · Gemini AI
    <br><br>
    © 2026 | Version 2.0
</div>
""", unsafe_allow_html=True)
