
import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui import apply_global_styles

st.set_page_config(
    page_title="AI-Powered Data Analytics Platform",
    page_icon="📊",
    layout="wide"
)

pages = [
    st.Page("pages/0_Dashboard.py", title="Home", icon="🏠", url_path="dashboard", default=True),
    st.Page("data_workspace.py", title="Data Workspace", icon="📊", url_path="data-workspace"),
    st.Page("data_preparation.py", title="Data Preparation", icon="🧹", url_path="data-preparation"),
    st.Page("business_analytics.py", title="Business Analytics", icon="📈", url_path="business-analytics"),
    st.Page("ai_assistant.py", title="AI Assistant", icon="🤖", url_path="ai-assistant"),
    st.Page("ml_studio.py", title="ML Studio", icon="🧠", url_path="ml-studio"),
    st.Page("anomaly_detection.py", title="Anomaly Detection", icon="🔍", url_path="anomaly-detection"),
    st.Page("report_generator.py", title="Report Generator", icon="📄", url_path="report-generator")
]

navigation = st.navigation(pages, position="sidebar")

apply_global_styles()
navigation.run()
