from __future__ import annotations

import hashlib
import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter
from starlette.datastructures import UploadFile

from enterprise_rag.ingestion.parsers import DocumentParseError, parse_document
from enterprise_rag.ingestion.storage import UploadStorageError, store_upload


@pytest.mark.parametrize("suffix", [".txt", ".md", ".markdown"])
def test_utf8_text_and_markdown_parsing_preserves_text(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"manual{suffix}"
    expected = "# Heading\n\nExact UTF-8 text: café.\n"
    path.write_text(expected, encoding="utf-8")
    assert parse_document(path, path.name) == expected


def test_docx_parsing(tmp_path: Path) -> None:
    path = tmp_path / "manual.docx"
    document = DocxDocument()
    document.add_paragraph("First paragraph.")
    document.add_paragraph("Second paragraph.")
    document.save(path)
    assert parse_document(path, path.name) == "First paragraph.\n\nSecond paragraph."


def test_pdf_parsing_joins_extracted_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manual.pdf"
    path.write_bytes(b"%PDF-fake-for-injected-reader")

    class Page:
        def __init__(self, text: str) -> None:
            self.text = text

        def extract_text(self) -> str:
            return self.text

    class Reader:
        is_encrypted = False
        pages = [Page("Page one."), Page("Page two.")]

        def __init__(self, _path: Path) -> None:
            pass

    monkeypatch.setattr("pypdf.PdfReader", Reader)
    assert parse_document(path, path.name) == "Page one.\n\nPage two."


def test_blank_damaged_and_encrypted_documents_are_rejected(tmp_path: Path) -> None:
    blank = tmp_path / "blank.txt"
    blank.write_text(" \n\t", encoding="utf-8")
    with pytest.raises(DocumentParseError, match="no usable text"):
        parse_document(blank, blank.name)

    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"not a PDF")
    with pytest.raises(DocumentParseError, match="damaged"):
        parse_document(damaged, damaged.name)

    encrypted = tmp_path / "encrypted.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.encrypt("secret")
    with encrypted.open("wb") as stream:
        writer.write(stream)
    with pytest.raises(DocumentParseError, match="encrypted"):
        parse_document(encrypted, encrypted.name)

    scanned = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with scanned.open("wb") as stream:
        writer.write(stream)
    with pytest.raises(DocumentParseError, match="no usable text"):
        parse_document(scanned, scanned.name)


def test_streamed_upload_preserves_bytes_sha_and_safe_name(tmp_path: Path) -> None:
    content = b"line one\nline two\n"
    upload = UploadFile(filename="manual.txt", file=BytesIO(content))
    stored = asyncio.run(
        store_upload(
            upload,
            upload_directory=tmp_path,
            max_bytes=100,
            chunk_bytes=3,
        )
    )
    assert stored.stored_path.read_bytes() == content
    assert stored.sha256 == hashlib.sha256(content).hexdigest()
    assert stored.stored_path.name != "manual.txt"
    assert stored.stored_path.suffix == ".txt"
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("../manual.txt", b"text", "path"),
        ("manual.exe", b"text", "unsupported"),
        ("empty.txt", b"", "empty"),
        ("large.txt", b"12345", "exceeds"),
    ],
)
def test_upload_rejects_path_traversal_type_empty_and_limit(
    tmp_path: Path,
    filename: str,
    content: bytes,
    message: str,
) -> None:
    upload = UploadFile(filename=filename, file=BytesIO(content))
    with pytest.raises(UploadStorageError, match=message):
        asyncio.run(
            store_upload(
                upload,
                upload_directory=tmp_path,
                max_bytes=4,
                chunk_bytes=2,
            )
        )
    assert not any(path.is_file() for path in tmp_path.iterdir())
