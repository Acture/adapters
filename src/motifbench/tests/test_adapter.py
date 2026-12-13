"""Tests for the MotifBench Harbor adapter (anti-leakage and generated task shape)."""

from __future__ import annotations

import hashlib
import json
import logging
import tomllib
from pathlib import Path

import pytest
from pypdf import PdfReader

from motifbench.adapter import PDF_TITLE, MotifBenchAdapter, clean_pdf_metadata


@pytest.fixture(scope="module")
def generated(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MotifBenchAdapter, list[Path]]:
    adapter = MotifBenchAdapter(
        tmp_path_factory.mktemp("datasets") / "motifbench", overwrite=True
    )
    task_dirs = adapter.run()
    return adapter, task_dirs


def test_generates_twelve_scene_group_tasks(
    generated: tuple[MotifBenchAdapter, list[Path]],
) -> None:
    _, task_dirs = generated
    assert len(task_dirs) == 12
    total = 0
    for task_dir in task_dirs:
        queries = json.loads(
            (task_dir / "environment" / "queries.json").read_text(encoding="utf-8")
        )
        total += len(queries)
    assert total == 270


def test_agent_visible_files_do_not_name_benchmark(
    generated: tuple[MotifBenchAdapter, list[Path]],
) -> None:
    """instruction.md and every environment/* file have zero case-insensitive 'motifbench' hits."""
    _, task_dirs = generated
    pdf_hashes: set[str] = set()
    for task_dir in task_dirs:
        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
        assert instruction.startswith("# Long-Document Literary Motif Recovery (")
        visible = [
            task_dir / "instruction.md",
            *sorted((task_dir / "environment").rglob("*")),
        ]
        for path in visible:
            if path.is_file():
                assert b"motifbench" not in path.read_bytes().lower(), path
        pdf_hashes.add(
            hashlib.sha256(
                (task_dir / "environment" / "macbeth.pdf").read_bytes()
            ).hexdigest()
        )
    assert len(pdf_hashes) == 1


def test_pdf_metadata_clean_and_pages_unchanged(
    generated: tuple[MotifBenchAdapter, list[Path]],
) -> None:
    adapter, task_dirs = generated
    cleaned = PdfReader(task_dirs[0] / "environment" / "macbeth.pdf", strict=True)
    source = PdfReader(adapter._resolve_assets()["macbeth_full.pdf"], strict=True)
    metadata = cleaned.metadata
    assert metadata is not None and metadata.title == PDF_TITLE
    for value in metadata.values():
        assert "motifbench" not in str(value).lower()
    xmp = cleaned.xmp_metadata
    assert xmp is not None and xmp.dc_title == {"x-default": PDF_TITLE}
    assert len(cleaned.pages) == len(source.pages) == 43
    for cleaned_page, source_page in zip(cleaned.pages, source.pages, strict=True):
        cleaned_contents = cleaned_page.get_contents()
        source_contents = source_page.get_contents()
        assert cleaned_contents is not None and source_contents is not None
        assert cleaned_contents.get_data() == source_contents.get_data()
        assert "motifbench" not in cleaned_page.extract_text().lower()


def test_clean_pdf_metadata_rejects_unsupported_layout() -> None:
    with pytest.raises(ValueError):
        clean_pdf_metadata(b"%PDF-1.7\nnot a classic xref pdf\n")


def test_task_toml_parses_without_docs_comment(
    generated: tuple[MotifBenchAdapter, list[Path]],
) -> None:
    _, task_dirs = generated
    for task_dir in task_dirs:
        raw = (task_dir / "task.toml").read_text(encoding="utf-8")
        assert raw.startswith('schema_version = "1.3"\n')
        assert "harborframework.com/docs" not in raw
        config = tomllib.loads(raw)
        assert config["artifacts"] == ["/workspace/predictions.json"]
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["agent"]["timeout_sec"] == 1800.0
        assert config["task"]["description"]


def test_filtered_rows_log_warning(
    generated: tuple[MotifBenchAdapter, list[Path]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter, _ = generated
    assets = adapter._resolve_assets()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name, path in assets.items():
        (data_dir / name).write_bytes(path.read_bytes())
    rows = (data_dir / "macbeth_clean.jsonl").read_text(encoding="utf-8").splitlines()
    extra = json.loads(rows[0])
    extra["motif_id"] = "not-a-real-motif"
    rows.append(json.dumps(extra))
    (data_dir / "macbeth_clean.jsonl").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    with caplog.at_level(logging.WARNING):
        MotifBenchAdapter(tmp_path / "out", data_dir=data_dir, overwrite=True).run()
    assert any("not-a-real-motif" in record.getMessage() for record in caplog.records)
