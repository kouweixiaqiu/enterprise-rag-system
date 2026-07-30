"""Reproducibly download the official NVIDIA TechQA-RAG-Eval snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import BinaryIO
from urllib.parse import quote
from urllib.request import Request, urlopen

from enterprise_rag.data.config import load_techqa_config


DEFAULT_CONFIG = Path("configs/techqa.toml")
RECEIPT_FILENAME = "download_receipt.json"
USER_AGENT = "enterprise-rag-system/0.1 TechQA downloader"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_url(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def _copy_response(source: BinaryIO, destination: Path) -> None:
    with destination.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)


def _download_file(url: str, destination: Path) -> None:
    part_path = destination.with_name(f"{destination.name}.part")
    part_path.unlink(missing_ok=True)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=120) as response:
            _copy_response(response, part_path)
        part_path.replace(destination)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def download_snapshot(config_path: Path = DEFAULT_CONFIG) -> dict:
    """Download the configured immutable snapshot and return its receipt."""
    config = load_techqa_config(config_path)
    api_url = (
        "https://huggingface.co/api/datasets/"
        f"{config.repository}/revision/{config.revision}"
    )
    repository_metadata = _read_json_url(api_url)
    resolved_revision = repository_metadata.get("sha")
    if resolved_revision != config.revision:
        raise ValueError(
            "resolved revision does not match pinned revision: "
            f"{resolved_revision!r} != {config.revision!r}"
        )
    declared_license = repository_metadata.get("cardData", {}).get("license")
    if (
        not isinstance(declared_license, str)
        or declared_license.lower() != config.license.lower()
    ):
        raise ValueError(
            "dataset card license differs from pinned config: "
            f"{declared_license!r} != {config.license!r}"
        )

    sibling_names = {
        sibling.get("rfilename")
        for sibling in repository_metadata.get("siblings", [])
        if isinstance(sibling, dict)
    }
    missing = sorted(set(config.files) - sibling_names)
    if missing:
        raise ValueError(f"configured source files absent from snapshot: {missing}")

    config.raw_dir.mkdir(parents=True, exist_ok=True)
    file_records: list[dict] = []
    for relative_name in config.files:
        destination = config.raw_dir / relative_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded_name = quote(relative_name, safe="/.")
        url = (
            f"https://huggingface.co/datasets/{config.repository}/resolve/"
            f"{resolved_revision}/{encoded_name}?download=true"
        )
        _download_file(url, destination)
        file_records.append(
            {
                "path": relative_name,
                "url": url,
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )

    receipt = {
        "schema_version": 1,
        "repository": config.repository,
        "source_page": f"https://huggingface.co/datasets/{config.repository}",
        "requested_revision": config.revision,
        "resolved_revision": resolved_revision,
        "repository_last_modified": repository_metadata.get("lastModified"),
        "license": config.license,
        "license_evidence": {
            "dataset_card_tag": declared_license,
            "preserved_file": "README.md",
        },
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "files": file_records,
    }
    receipt_path = config.raw_dir / RECEIPT_FILENAME
    receipt_path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the pinned official NVIDIA TechQA-RAG-Eval snapshot."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"source configuration (default: {DEFAULT_CONFIG})",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    receipt = download_snapshot(args.config)
    print(
        json.dumps(
            {
                "repository": receipt["repository"],
                "revision": receipt["resolved_revision"],
                "files": len(receipt["files"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
