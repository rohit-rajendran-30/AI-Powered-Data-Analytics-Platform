
import streamlit as st
import sys
from pathlib import Path

# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import (
    load_dataset,
    get_dataset,
    get_dataset_name,
    clear_dataset
)

# --------------------------------
# PAGE STYLING
# --------------------------------

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

.hero {
    padding: 38px;
    border-radius: 20px;
    background: linear-gradient(120deg, #172554, #312e81, #1e1b4b);
    border: 1px solid #4338ca;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 750;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
    line-height: 1.7;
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
    height: 220px;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
}

.feature-icon {
    font-size: 32px;
    margin-bottom: 12px;
}

.feature-card h3 {
    color: #f8fafc;
    font-size: 19px;
}

.feature-card p {
    color: #cbd5e1;
    font-size: 14px;
    line-height: 1.6;
}

.workflow-card {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 17px;
    min-height: 120px;
}

.workflow-card h4 {
    color: #f8fafc;
    margin-bottom: 8px;
}

.workflow-card p {
    color: #cbd5e1;
    font-size: 13px;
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

st.markdown(
    """
    <div class="hero">
        <div class="version">VERSION 2.0 · AI ANALYTICS</div>
        <h1>📊 AI-Powered Data Analytics Platform</h1>
        <p>
            Unlock the power of your data with intelligent analytics,
            AI-driven insights, predictive machine learning and
            interactive business intelligence — all in one platform.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------
# GETTING STARTED
# --------------------------------

st.markdown(
    '<div class="section-heading">👋 Welcome! Get Started</div>',
    unsafe_allow_html=True
)

st.write(
    "New here? Follow these simple steps to start exploring your data."
)

step1, step2, step3 = st.columns(3)

with step1:
    st.markdown("""
    <div class="workflow-card">
        <h4>1. 📂 Upload Data</h4>
        <p>Upload your CSV or Excel dataset using the workspace below.</p>
    </div>
    """, unsafe_allow_html=True)

with step2:
    st.markdown("""
    <div class="workflow-card">
        <h4>2. 🔍 Explore & Analyze</h4>
        <p>Clean your data, visualize trends and discover useful insights.</p>
    </div>
    """, unsafe_allow_html=True)

with step3:
    st.markdown("""
    <div class="workflow-card">
        <h4>3. 📄 Generate Results</h4>
        <p>Train models, detect anomalies and create downloadable reports.</p>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------
# DATASET WORKSPACE
# --------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">📂 Dataset Workspace</div>',
    unsafe_allow_html=True
)

st.caption(
    "Upload your dataset once to make it available across the platform."
)

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"],
    key="central_dataset_uploader"
)

if uploaded_file is not None:
    current_name = get_dataset_name()

    if current_name != uploaded_file.name:
        try:
            load_dataset(uploaded_file)
            st.success("Dataset uploaded successfully!")
        except Exception as e:
            st.error(f"Unable to load the dataset: {e}")

df = get_dataset()

if df is not None:

    st.success(f"Dataset ready: {get_dataset_name()}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📋 Total Records", f"{df.shape[0]:,}")

    with col2:
        st.metric("📊 Total Columns", f"{df.shape[1]:,}")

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

    if st.button("🗑️ Remove Current Dataset"):
        clear_dataset()
        st.rerun()

    st.caption(
        "Your active dataset is shared across the platform pages."
    )

else:
    st.info(
        "Upload a CSV or Excel file above to activate your analytics workspace."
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
    "Eight integrated sections to support your complete data analytics workflow."
)

# First row
col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🏠</div>
        <h3>Home Dashboard</h3>
        <p>Start your analytics journey and monitor your active dataset.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <h3>Data Workspace</h3>
        <p>Explore datasets, inspect statistics, create visualizations and export data.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧹</div>
        <h3>Data Preparation</h3>
        <p>Handle missing values, remove duplicates and prepare data for machine learning.</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📈</div>
        <h3>Business Analytics</h3>
        <p>Analyze sales, profitability, customer segments and business trends.</p>
    </div>
    """, unsafe_allow_html=True)

# Second row
col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤖</div>
        <h3>AI Assistant</h3>
        <p>Ask questions about your data and generate AI-powered insights using Gemini.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <h3>ML Studio</h3>
        <p>Train, compare and evaluate machine learning models and make predictions.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🔍</div>
        <h3>Anomaly Detection</h3>
        <p>Identify unusual records and potential outliers in your datasets.</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📄</div>
        <h3>Report Generator</h3>
        <p>Create professional PDF reports containing important business findings.</p>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------
# PRIVACY NOTICE
# --------------------------------

st.divider()

st.markdown("### 🔒 Data Usage Notice")

st.info(
    "Upload only datasets you are authorized to use. "
    "Avoid uploading passwords, personal information, "
    "financial account details or confidential business data. "
    "AI features may send relevant dataset information to "
    "the configured Gemini service for processing."
)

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
