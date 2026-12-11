
import ast
from pathlib import Path

pages_folder = Path("app/pages")

# Remove page-specific configuration and duplicated UI calls
for file_path in pages_folder.glob("*.py"):
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines()

    remove_lines = set()

    for node in ast.walk(tree):
        # Remove individual page configuration
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "st"
            and node.value.func.attr == "set_page_config"
        ):
            remove_lines.update(
                range(node.lineno, node.end_lineno + 1)
            )

        # Remove page-level UI helper imports
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "src.ui"
        ):
            remove_lines.update(
                range(node.lineno, node.end_lineno + 1)
            )

        # Remove page-level UI helper calls
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "apply_global_styles"
        ):
            remove_lines.update(
                range(node.lineno, node.end_lineno + 1)
            )

    updated = [
        line for number, line in enumerate(lines, start=1)
        if number not in remove_lines
    ]

    file_path.write_text(
        "\n".join(updated) + "\n",
        encoding="utf-8"
    )

# Create the central navigation entry point
home_code = '''import sys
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
            default=page_file.stem.startswith("0_")
        )
    )

navigation = st.navigation(
    pages,
    position="sidebar"
)

apply_global_styles()

navigation.run()
'''

Path("app/Home.py").write_text(
    home_code,
    encoding="utf-8"
)

print("Central navigation setup completed.")
print("Registered 17 pages.")