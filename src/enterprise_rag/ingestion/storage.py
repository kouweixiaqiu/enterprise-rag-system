from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Protocol


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


class UploadStorageError(ValueError):
    """A safe, user-facing upload validation error."""


class AsyncUpload(Protocol):
    filename: str | None
    content_type: str | None

    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class StoredUpload:
    original_filename: str
    stored_path: Path
    media_type: str
    size_bytes: int
    sha256: str


def validate_filename(filename: str | None) -> tuple[str, str]:
    if not filename or "\x00" in filename:
        raise UploadStorageError("a valid filename is required")
    if filename != PurePath(filename).name or "\\" in filename or "/" in filename:
        raise UploadStorageError("filename must not contain a path")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UploadStorageError(
            "unsupported file type; use TXT, Markdown, PDF, or DOCX"
        )
    return filename, suffix


async def store_upload(
    upload: AsyncUpload,
    *,
    upload_directory: Path,
    max_bytes: int,
    chunk_bytes: int,
) -> StoredUpload:
    original_filename, suffix = validate_filename(upload.filename)
    upload_directory.mkdir(parents=True, exist_ok=True)
    storage_name = f"{uuid.uuid4().hex}{suffix}"
    final_path = upload_directory / storage_name
    temporary_path = upload_directory / f".{storage_name}.part"
    digest = hashlib.sha256()
    total = 0
    try:
        with temporary_path.open("xb") as stream:
            while True:
                block = await upload.read(chunk_bytes)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise UploadStorageError(
                        f"file exceeds the configured {max_bytes} byte limit"
                    )
                stream.write(block)
                digest.update(block)
            stream.flush()
            os.fsync(stream.fileno())
        if total == 0:
            raise UploadStorageError("empty files are not accepted")
        temporary_path.replace(final_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise
    return StoredUpload(
        original_filename=original_filename,
        stored_path=final_path,
        media_type=upload.content_type or "application/octet-stream",
        size_bytes=total,
        sha256=digest.hexdigest(),
    )
