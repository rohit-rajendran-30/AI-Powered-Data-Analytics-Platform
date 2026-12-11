
import ast
from pathlib import Path

pages_folder = Path("app/pages")

for file_path in pages_folder.glob("*.py"):
    source = file_path.read_text(encoding="utf-8")

    try:
        tree = ast.parse(source)
    except SyntaxError:
        print(f"Skipped (syntax error): {file_path.name}")
        continue

    lines = source.splitlines()

    # Find existing imports and page configuration
    dataset_import = None
    page_config = None
    has_ui_import = "from src.ui import apply_global_styles" in source
    has_ui_call = "apply_global_styles()" in source

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.dataset_manager":
            dataset_import = node

        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "st"
                and func.attr == "set_page_config"
            ):
                page_config = node

    if dataset_import is None or page_config is None:
        print(f"Skipped (required import/config not found): {file_path.name}")
        continue

    changes = []

    if not has_ui_import:
        changes.append((
            dataset_import.end_lineno,
            "from src.ui import apply_global_styles"
        ))

    if not has_ui_call:
        changes.append((
            page_config.end_lineno,
            "apply_global_styles()"
        ))

    # Insert from bottom to top so line numbers remain valid
    for line_number, new_line in sorted(changes, reverse=True):
        lines.insert(line_number, new_line)

    if changes:
        file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Updated: {file_path.name}")
    else:
        print(f"Already updated: {file_path.name}")

print("\nGlobal UI styling setup completed.")
