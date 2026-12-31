"""Direct PDF delivery records for the RetainPDF backend.

The record binds the selected source/layout specification to the generated
files. It records delivery integrity only; it does not assess translation or
rendering quality.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

MANIFEST_NAME = "direct-export.json"
SPEC_NAME = "retain-spec.json"
SCHEMA = "retain-direct-export-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_artifact(value, directory: Path) -> Path:
    if not isinstance(value, (str, os.PathLike)) or not str(value):
        raise ValueError("Missing direct delivery artifact path")
    path = Path(value)
    if not path.is_absolute():
        path = directory / path
    if path.is_symlink() or not path.is_file():
        raise ValueError("Direct delivery artifact is missing or unsafe")
    resolved = path.resolve()
    if resolved.parent != directory.resolve():
        raise ValueError(
            "Direct delivery artifact must stay inside its output directory"
        )
    return resolved


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_direct_export(spec: dict, output) -> dict:
    """Persist the current direct-export spec and bind the two output PDFs."""
    directory = Path(output).resolve()
    if not isinstance(spec, dict) or spec.get("delivery_mode") != "direct":
        raise ValueError("Direct export requires a direct delivery spec")
    if not directory.is_dir():
        raise ValueError("Direct export output directory does not exist")

    spec_path = directory / SPEC_NAME
    if spec_path.is_symlink():
        raise ValueError("Direct export spec is unsafe")
    _atomic_json(spec_path, spec)

    artifacts = {}
    for kind in ("mono", "dual"):
        path = _local_artifact(spec.get(kind), directory)
        artifacts[kind] = {"path": path.name, "sha256": _sha256(path)}

    manifest = {
        "schema": SCHEMA,
        "delivery_mode": "direct",
        "export_status": "unverified",
        "spec_sha256": _sha256(spec_path),
        "artifacts": artifacts,
    }
    _atomic_json(directory / MANIFEST_NAME, manifest)
    result = read_direct_export(directory)
    if result is None:
        raise RuntimeError("Direct export binding could not be reopened")
    return result


def read_direct_export(directory) -> dict | None:
    """Return paths only when the direct record still matches its spec/files."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        return None
    manifest_path = directory / MANIFEST_NAME
    spec_path = directory / SPEC_NAME
    try:
        if manifest_path.is_symlink() or spec_path.is_symlink():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != SCHEMA
            or manifest.get("delivery_mode") != "direct"
            or manifest.get("export_status") != "unverified"
            or not isinstance(spec, dict)
            or spec.get("delivery_mode") != "direct"
            or manifest.get("spec_sha256") != _sha256(spec_path)
        ):
            return None
        records = manifest.get("artifacts")
        if not isinstance(records, dict):
            return None
        result = {
            "delivery_mode": "direct",
            "export_status": "unverified",
            "spec": str(spec_path),
        }
        for kind in ("mono", "dual"):
            record = records.get(kind)
            if not isinstance(record, dict) or not isinstance(record.get("path"), str):
                return None
            expected = spec.get(kind)
            expected_path = _local_artifact(expected, directory)
            if record["path"] != expected_path.name:
                return None
            actual_path = _local_artifact(record["path"], directory)
            if record.get("sha256") != _sha256(actual_path):
                return None
            result[kind] = str(actual_path)
        return result
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
