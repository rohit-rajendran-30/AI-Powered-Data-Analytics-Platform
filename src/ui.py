
import streamlit as st

def apply_global_styles():
    st.markdown("""
    <style>
    /* Main sidebar */
    section[data-testid="stSidebar"] {
        background: #111827 !important;
        border-right: 1px solid #263449;
    }

    /* Sidebar content */
    section[data-testid="stSidebar"] > div {
        background: #111827 !important;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Navigation links */
    section[data-testid="stSidebar"] a {
        border-radius: 8px;
        margin-bottom: 5px;
        padding: 9px 12px;
        transition: background-color 0.2s ease;
    }

    section[data-testid="stSidebar"] a:hover {
        background-color: #263449 !important;
        color: #a78bfa !important;
    }

    section[data-testid="stSidebar"] a[aria-current="page"] {
        background-color: #312e81 !important;
        color: #ffffff !important;
        font-weight: 600;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #334155;
    }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## 📊 AI Analytics")
        st.caption("Intelligent Data Workspace")
        st.divider()
