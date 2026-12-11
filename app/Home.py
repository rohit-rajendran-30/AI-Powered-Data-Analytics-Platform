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

pages_folder = Path(__file__).parent / "pages"

page_files = sorted(
    pages_folder.glob("*.py"),
    key=lambda p: int(p.stem.split("_")[0])
    if p.stem.split("_")[0].isdigit() else 999
)

pages = []

for page_file in page_files:
    if page_file.stem.startswith("0_"):
        title = "Home"
        icon = "🏠"
    else:
        title = page_file.stem.split("_", 1)[1].replace("_", " ")
        icon = "📊"

    pages.append(
    st.Page(
        f"pages/{page_file.name}",
        title=title,
        icon=icon,
        url_path=(
            "dashboard"
            if page_file.stem.startswith("0_")
            else page_file.stem.lower()
        ),
        default=page_file.stem.startswith("0_")
    )
)

navigation = st.navigation(
    pages,
    position="sidebar"
)

apply_global_styles()

navigation.run()
