from __future__ import annotations

from pathlib import Path


class DocumentParseError(ValueError):
    """A safe parser failure that does not expose server paths."""


def _validate_text(text: str) -> str:
    if not text.strip():
        raise DocumentParseError("document contains no usable text")
    return text


def _parse_utf8(path: Path) -> str:
    try:
        return _validate_text(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise DocumentParseError("text files must use valid UTF-8") from exc


def _parse_pdf(path: Path) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise DocumentParseError("encrypted PDF files are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError("PDF is damaged or cannot be parsed") from exc
    return _validate_text("\n\n".join(pages))


def _parse_docx(path: Path) -> str:
    from docx import Document as DocxDocument

    try:
        document = DocxDocument(path)
        text = "\n\n".join(paragraph.text for paragraph in document.paragraphs)
    except Exception as exc:
        raise DocumentParseError("DOCX is damaged or cannot be parsed") from exc
    return _validate_text(text)


def parse_document(path: Path, original_filename: str) -> str:
    suffix = Path(original_filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return _parse_utf8(path)
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    raise DocumentParseError("unsupported file type")
