"""Versioned, reversible local trace-store migration."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


STORAGE_VERSION = 1
TRACE_FILE = "run_traces.jsonl"
MANIFEST_FILE = "storage_version.json"
BACKUP_FILE = "run_traces.pre-v1.bak"


def migrate_trace_store(support_dir: Path) -> Path:
    """Create the v1 metadata trace store, preserving any pre-existing file."""
    support_dir.mkdir(parents=True, exist_ok=True)
    try:
        support_dir.chmod(0o700)
    except OSError:
        pass
    manifest_path = support_dir / MANIFEST_FILE
    trace_path = support_dir / TRACE_FILE
    backup_path = support_dir / BACKUP_FILE
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != STORAGE_VERSION:
            raise RuntimeError("The local trace store version is unsupported.")
        return trace_path

    had_existing_trace = trace_path.exists()
    if had_existing_trace:
        if not backup_path.exists():
            temporary_backup = backup_path.with_suffix(".bak.tmp")
            shutil.copy2(trace_path, temporary_backup)
            os.replace(temporary_backup, backup_path)
    temporary_trace = trace_path.with_suffix(".jsonl.tmp")
    temporary_trace.write_text("", encoding="utf-8")
    os.replace(temporary_trace, trace_path)
    manifest = {
        "version": STORAGE_VERSION,
        "had_existing_trace": had_existing_trace,
        "backup_file": BACKUP_FILE if had_existing_trace else None,
    }
    temp_manifest = manifest_path.with_suffix(".tmp")
    temp_manifest.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    try:
        manifest_path.chmod(0o600)
        trace_path.chmod(0o600)
        if backup_path.exists():
            backup_path.chmod(0o600)
    except OSError:
        pass
    return trace_path


def rollback_trace_store(support_dir: Path) -> None:
    """Revert only the v1 trace-store files; leave attestations and other data."""
    manifest_path = support_dir / MANIFEST_FILE
    trace_path = support_dir / TRACE_FILE
    backup_path = support_dir / BACKUP_FILE
    if not manifest_path.exists():
        return
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != STORAGE_VERSION:
        raise RuntimeError("The local trace store version is unsupported.")
    if manifest.get("had_existing_trace"):
        if not backup_path.exists():
            raise RuntimeError("The trace-store backup is missing; rollback stopped safely.")
        shutil.copy2(backup_path, trace_path)
    else:
        trace_path.unlink(missing_ok=True)
    backup_path.unlink(missing_ok=True)
    manifest_path.unlink()
