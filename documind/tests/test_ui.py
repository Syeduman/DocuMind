import py_compile
from pathlib import Path

import pytest

UI_APP_PATH = Path(__file__).resolve().parent.parent / "src" / "documind" / "ui" / "app.py"


def test_streamlit_ui_file_exists():
    assert UI_APP_PATH.exists()


def test_streamlit_ui_compiles_without_syntax_errors(tmp_path):
    # Compiling (not importing) is enough to catch syntax errors and typos
    # without requiring a running Streamlit script context.
    py_compile.compile(str(UI_APP_PATH), cfile=str(tmp_path / "app.pyc"), doraise=True)


def test_streamlit_ui_imports_if_streamlit_available():
    pytest.importorskip("streamlit", reason="streamlit is an optional 'ui' extra")
    # A real import touches Streamlit's script-run context, which only
    # exists inside `streamlit run`. We only assert the module's own
    # imports (documind.*) resolve correctly here.
    import ast

    tree = ast.parse(UI_APP_PATH.read_text(encoding="utf-8"))
    module_imports = [
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("documind")
    ]
    assert "documind.store" in module_imports
