"""Deterministic public dataset downloader and SHA-256 manifest writer."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rumpun.ingest.sources import MILESTONE1_FILES, RemoteFile

USER_AGENT = "rumpun-data-ingest/0.1 (+https://github.com/frsswq/rumpun)"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[str]:
    """Extract a zip archive while rejecting path traversal entries."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()
    extracted: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(resolved_root)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as src, member_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(member.filename)
    return sorted(extracted)


def download_file(spec: RemoteFile, raw_root: Path, force: bool = False) -> dict[str, Any]:
    """Download one remote file into data/raw and return its manifest record."""
    dest = raw_root / spec.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    retrieved_now = False
    if force or not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(req, timeout=120) as response, tmp_dest.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp_dest.replace(dest)
        retrieved_now = True

    extracted_files: list[str] = []
    if spec.extract_dir is not None:
        extract_target = raw_root / spec.extract_dir
        if (
            force
            or retrieved_now
            or not extract_target.exists()
            or not any(extract_target.iterdir())
        ):
            extracted_files = safe_extract_zip(dest, extract_target)
        else:
            extracted_files = sorted(
                str(p.relative_to(extract_target)) for p in extract_target.rglob("*") if p.is_file()
            )

    record: dict[str, Any] = {
        "dataset": spec.dataset,
        "rel_path": spec.rel_path,
        "url": spec.url,
        "license": spec.license,
        "attribution": spec.attribution,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "retrieved_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if spec.extract_dir is not None:
        record["extract_dir"] = spec.extract_dir
        record["extracted_file_count"] = len(extracted_files)
    return record


def write_manifest(records: list[dict[str, Any]], manifests_dir: Path) -> tuple[Path, Path]:
    """Write tracked JSON and Markdown provenance manifests."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "milestone": "milestone_1",
        "generated_utc": generated_utc,
        "file_count": len(records),
        "files": records,
    }
    json_path = manifests_dir / "milestone1_sources.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Milestone 1 Source Manifest",
        "",
        f"Generated UTC: `{generated_utc}`.",
        f"Total verified files: `{len(records)}`.",
        "",
        "| Dataset | Local Path (`data/raw/`) | Bytes | SHA-256 (prefix) | License |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for item in records:
        lines.append(
            f"| `{item['dataset']}` | `{item['rel_path']}` | {item['bytes']:,} | "
            f"`{item['sha256'][:16]}` | {item['license']} |"
        )
    lines.append("")
    md_path = manifests_dir / "milestone1_sources.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def download_milestone1(
    repo_root: Path,
    force: bool = False,
) -> tuple[list[dict[str, Any]], Path, Path]:
    """Download all Milestone 1 files and write verified SHA-256 manifests."""
    raw_root = repo_root / "data" / "raw"
    manifests_dir = repo_root / "data" / "manifests"
    records = [download_file(spec, raw_root=raw_root, force=force) for spec in MILESTONE1_FILES]
    json_path, md_path = write_manifest(records, manifests_dir=manifests_dir)
    return records, json_path, md_path
