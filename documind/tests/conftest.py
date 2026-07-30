from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_docs_dir() -> Path:
    """The bundled demo documents, used so tests reflect a realistic corpus."""
    path = REPO_ROOT / "sample_docs"
    assert path.exists(), "sample_docs/ is missing from the repo"
    return path
