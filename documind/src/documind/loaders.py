"""Load plain-text, Markdown, and PDF documents from a folder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from documind.config import SUPPORTED_EXTENSIONS


@dataclass(frozen=True)
class Document:
    """A single loaded source document."""

    source: str  # relative filename, used for citations
    path: str  # absolute path on disk
    text: str


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # imported lazily so a missing/broken PDF backend

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(folder: str | Path, recursive: bool = True) -> list[Document]:
    """Load every supported file under ``folder`` into a list of Documents.

    Unsupported file types are silently skipped. Files that fail to parse
    (e.g. an image-only scanned PDF with no extractable text) are skipped
    with their text left empty, rather than raising, so one bad file can't
    break an entire ingest run.
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"No such folder: {folder_path}")

    pattern = "**/*" if recursive else "*"
    documents: list[Document] = []

    for path in sorted(folder_path.glob(pattern)):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            if path.suffix.lower() == ".pdf":
                text = _read_pdf(path)
            else:
                text = _read_text(path)
        except Exception:  # noqa: BLE001 - one unreadable file shouldn't abort the whole ingest
            text = ""

        text = text.strip()
        if not text:
            continue

        documents.append(
            Document(
                source=str(path.relative_to(folder_path)),
                path=str(path.resolve()),
                text=text,
            )
        )

    return documents
