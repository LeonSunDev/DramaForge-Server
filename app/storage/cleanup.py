"""Conservative, offline cleanup for files owned by DramaForge storage."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import stat
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config.settings import settings
from app.database import Asset, engine
from app.database.revisions import assert_database_current
from app.storage.maintenance import StorageLock

logger = logging.getLogger(__name__)
UUID_TEXT = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
UUID_NAME = re.compile(rf"^{UUID_TEXT}(?:\.upload|\.derived)?$")


def _resolved_references(paths: set[str], storage_root: Path) -> set[str]:
    resolved: set[str] = set()
    for value in paths:
        path = Path(value)
        resolved.add(str(path.resolve(strict=False)))
        if not path.is_absolute():
            resolved.add(str((storage_root / path).resolve(strict=False)))
    return resolved


async def clean_storage(
    root: Path,
    *,
    temporary_retention_seconds: int = 86400,
    orphan_retention_seconds: int = 86400,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Preview or remove old, unreferenced UUID files under owned directories.

    Applying cleanup requires the same exclusive lock used by the API process.
    A caller which cannot prove exclusive access can still request a read-only
    preview, but it cannot unlink any file.
    """
    root = root.resolve()
    report: dict[str, Any] = {
        "scanned_files": 0,
        "temporary_candidates": [],
        "orphan_candidates": [],
        "protected_files": [],
        "skipped_files": [],
        "deleted_files": [],
        "reclaimable_bytes": 0,
        "reclaimed_bytes": 0,
        "errors": [],
        "dry_run": dry_run,
    }
    lock = StorageLock(root)
    # A preview is read-only, so it must not create the lock file or storage root.
    try:
        locked = lock.acquire() if not dry_run else False
    except OSError as exc:
        logger.exception("cannot obtain storage maintenance lock")
        report["errors"].append({"stage": "storage_lock", "error": type(exc).__name__})
        return report
    if not locked and not dry_run:
        message = "Storage is active; exclusive offline maintenance lock is required"
        logger.error(message)
        report["errors"].append(message)
        return report

    try:
        try:
            database_path = engine.url.database
            if (
                engine.url.get_backend_name() == "sqlite"
                and database_path not in {None, ":memory:"}
                and not Path(database_path).exists()
            ):
                raise RuntimeError("configured SQLite database file does not exist")
            await assert_database_current(engine)
            async with engine.connect() as connection:
                reference_paths = set((await connection.execute(select(Asset.path))).scalars())
            referenced = _resolved_references(reference_paths, root)
        except Exception as exc:
            logger.exception("cleanup refused because database validation failed")
            report["errors"].append(
                {"stage": "database_check", "error": type(exc).__name__}
            )
            return report

        now = time.time()
        candidates = (
            ("temp", temporary_retention_seconds, "temporary_candidates"),
            ("assets", orphan_retention_seconds, "orphan_candidates"),
        )
        for name, retention, bucket in candidates:
            directory = root / name
            if not directory.exists() and not directory.is_symlink():
                continue
            try:
                if directory.is_symlink() or not directory.is_dir():
                    report["skipped_files"].append(
                        {"path": name, "reason": "owned directory is a symlink or not a directory"}
                    )
                    continue
                if directory.resolve().parent != root:
                    report["skipped_files"].append(
                        {"path": name, "reason": "owned directory escapes storage root"}
                    )
                    continue
                entries = list(directory.iterdir())
            except OSError as exc:
                logger.exception("cannot inspect owned storage directory %s", name)
                report["errors"].append({"path": name, "error": type(exc).__name__})
                continue

            for entry in entries:
                report["scanned_files"] += 1
                try:
                    if entry.is_symlink():
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "symbolic links are never followed"}
                        )
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "not a regular file"}
                        )
                        continue
                    expected_name = UUID_NAME.fullmatch(entry.name) is not None
                    if name == "assets":
                        expected_name = re.fullmatch(UUID_TEXT, entry.name) is not None
                    if not expected_name:
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "unknown filename"}
                        )
                        continue
                    resolved = str(entry.resolve(strict=True))
                    if directory.resolve() not in Path(resolved).parents:
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "file escapes owned directory"}
                        )
                        continue
                    if resolved in referenced:
                        report["protected_files"].append(entry.name)
                        continue
                    age = now - info.st_mtime
                    if age < retention:
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "retention not elapsed"}
                        )
                        continue

                    item = {"path": entry.name, "size_bytes": info.st_size}
                    report[bucket].append(item)
                    report["reclaimable_bytes"] += info.st_size
                    if dry_run:
                        continue

                    # Re-read the database before each unlink. The maintenance
                    # lock excludes this service; this also protects against
                    # references added by tools that use the same database.
                    async with engine.connect() as connection:
                        latest_paths = set(
                            (await connection.execute(select(Asset.path))).scalars()
                        )
                    if resolved in _resolved_references(latest_paths, root):
                        report["protected_files"].append(entry.name)
                        continue
                    current = entry.stat(follow_symlinks=False)
                    if (
                        entry.is_symlink()
                        or not stat.S_ISREG(current.st_mode)
                        or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
                    ):
                        report["skipped_files"].append(
                            {"path": entry.name, "reason": "file identity changed during cleanup"}
                        )
                        continue
                    entry.unlink()
                    report["deleted_files"].append(entry.name)
                    report["reclaimed_bytes"] += info.st_size
                except Exception as exc:
                    logger.exception("cleanup failed for controlled candidate %s", entry.name)
                    report["errors"].append({"path": entry.name, "error": type(exc).__name__})
        return report
    finally:
        lock.release()


async def _main() -> int:
    parser = argparse.ArgumentParser(description="Safely inspect or clean DramaForge storage")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    mode.add_argument("--apply", action="store_true", help="delete eligible files offline")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument("--storage-root", type=Path, default=settings.storage_root)
    args = parser.parse_args()
    report = await clean_storage(
        args.storage_root,
        temporary_retention_seconds=settings.temporary_retention_seconds,
        orphan_retention_seconds=settings.orphan_retention_seconds,
        dry_run=not args.apply,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    await engine.dispose()
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
