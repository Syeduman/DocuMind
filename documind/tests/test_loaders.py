import pytest

from documind.loaders import load_documents


def test_loads_txt_and_md_files(tmp_path):
    (tmp_path / "a.txt").write_text("hello from a text file", encoding="utf-8")
    (tmp_path / "b.md").write_text("# hello from markdown", encoding="utf-8")

    docs = load_documents(tmp_path)

    sources = {d.source for d in docs}
    assert sources == {"a.txt", "b.md"}


def test_skips_unsupported_extensions(tmp_path):
    (tmp_path / "keep.txt").write_text("keep me", encoding="utf-8")
    (tmp_path / "skip.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "skip.docx").write_bytes(b"not a real docx")

    docs = load_documents(tmp_path)

    assert [d.source for d in docs] == ["keep.txt"]


def test_skips_empty_files(tmp_path):
    (tmp_path / "empty.txt").write_text("   \n  ", encoding="utf-8")
    (tmp_path / "real.txt").write_text("actual content", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert [d.source for d in docs] == ["real.txt"]


def test_recursive_by_default(tmp_path):
    nested = tmp_path / "subfolder"
    nested.mkdir()
    (nested / "nested.txt").write_text("nested content", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert any(d.source.endswith("nested.txt") for d in docs)


def test_missing_folder_raises():
    with pytest.raises(FileNotFoundError):
        load_documents("/no/such/folder/exists")


def test_bundled_sample_docs_all_load(sample_docs_dir):
    docs = load_documents(sample_docs_dir)
    # Four demo files ship with the repo: onboarding, remote work,
    # expenses, and benefits.
    assert len(docs) >= 4
    assert all(d.text for d in docs)
