from documind.cli import main


def test_ingest_then_ask_end_to_end(tmp_path, sample_docs_dir, capsys):
    index_path = tmp_path / "index.pkl"

    exit_code = main(["ingest", str(sample_docs_dir), "--index", str(index_path)])
    assert exit_code == 0
    assert index_path.exists()
    capsys.readouterr()  # clear ingest output

    exit_code = main(
        ["ask", "How many vacation days do employees get?", "--index", str(index_path)]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "benefits.txt" in out


def test_ingest_on_folder_with_no_supported_files_returns_error(tmp_path, capsys):
    empty_folder = tmp_path / "empty"
    empty_folder.mkdir()

    exit_code = main(["ingest", str(empty_folder), "--index", str(tmp_path / "index.pkl")])

    assert exit_code == 1
    assert "No supported documents" in capsys.readouterr().out


def test_ask_without_an_existing_index_fails_gracefully(tmp_path, capsys):
    missing_index = tmp_path / "nope.pkl"

    exit_code = main(["ask", "anything", "--index", str(missing_index)])

    assert exit_code == 1
    assert "No index found" in capsys.readouterr().err


def test_ask_respects_k_argument(tmp_path, sample_docs_dir, capsys):
    index_path = tmp_path / "index.pkl"
    main(["ingest", str(sample_docs_dir), "--index", str(index_path)])
    capsys.readouterr()

    main(["ask", "policy", "--index", str(index_path), "--k", "1"])
    out = capsys.readouterr().out

    # exactly one numbered passage should appear with k=1
    assert out.count("relevance") == 1
