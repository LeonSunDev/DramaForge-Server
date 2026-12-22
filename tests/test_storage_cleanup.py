import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database import Asset, Base, configure_sqlite_engine
from app.storage import cleanup
from app.storage.maintenance import StorageLock


@pytest.mark.asyncio
async def test_cleanup_dryrun_apply_and_protected_files(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'store'; (root / 'temp').mkdir(parents=True); (root / 'assets').mkdir()
    temp = root / 'temp' / '12345678-1234-1234-1234-123456789abc.upload'; temp.write_bytes(b'temp')
    orphan = root / 'assets' / '12345678-1234-1234-1234-123456789abc'; orphan.write_bytes(b'orphan')
    young = root / 'temp' / 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa.upload'; young.write_bytes(b'young')
    unknown = root / 'temp' / 'notes.txt'; unknown.write_bytes(b'unknown')
    jobs = root / 'jobs'; jobs.mkdir()
    job_output = jobs / '12345678-1234-1234-1234-123456789abc'; job_output.write_bytes(b'job output')
    outside = tmp_path / 'outside.bin'; outside.write_bytes(b'outside')
    escaped = root / 'temp' / 'dddddddd-dddd-dddd-dddd-dddddddddddd.upload'
    escaped.symlink_to(outside)
    old = time.time() - 100; os.utime(temp, (old, old)); os.utime(orphan, (old, old))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cleanup.db'}"); configure_sqlite_engine(engine)
    async with engine.begin() as conn: await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    protected = root / 'assets' / 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'; protected.write_bytes(b'x')
    derived = root / 'assets' / 'cccccccc-cccc-cccc-cccc-cccccccccccc'; derived.write_bytes(b'y')
    async with factory() as session:
        session.add_all([
            Asset(filename='original.png',media_type='image/png',path=str(protected),sha256='p',size=1,protected=True),
            Asset(filename='derived.png',media_type='image/png',path=str(derived),sha256='d',size=1,protected=False),
        ]); await session.commit()
    monkeypatch.setattr(cleanup, 'engine', engine)
    async def version_ok(_engine): return None
    monkeypatch.setattr(cleanup, 'assert_database_current', version_ok)
    preview = await cleanup.clean_storage(root, temporary_retention_seconds=50, orphan_retention_seconds=50)
    assert temp.exists() and orphan.exists() and preview['reclaimable_bytes'] == 10
    assert protected.name in preview['protected_files'] and derived.name in preview['protected_files'] and young.exists()
    assert any(item['reason'] == 'unknown filename' for item in preview['skipped_files'])
    assert any(item['reason'] == 'symbolic links are never followed' for item in preview['skipped_files'])
    applied = await cleanup.clean_storage(root, temporary_retention_seconds=50, orphan_retention_seconds=50, dry_run=False)
    assert not temp.exists() and not orphan.exists() and protected.exists() and derived.exists() and young.exists()
    assert applied['reclaimed_bytes'] == 10
    assert unknown.exists() and escaped.is_symlink() and outside.exists() and job_output.exists()
    await engine.dispose()

@pytest.mark.asyncio
async def test_cleanup_refuses_when_database_check_fails(tmp_path: Path, monkeypatch) -> None:
    root=tmp_path/'root'; (root/'temp').mkdir(parents=True)
    candidate=root/'temp'/'12345678-1234-1234-1234-123456789abc.upload'; candidate.write_text('x')
    async def failed(_engine): raise RuntimeError('bad db')
    monkeypatch.setattr(cleanup, 'assert_database_current', failed)
    report=await cleanup.clean_storage(root, dry_run=False)
    assert candidate.exists() and report['errors']


@pytest.mark.asyncio
async def test_cleanup_does_not_create_missing_sqlite_database(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'missing-db-storage'
    (root / 'temp').mkdir(parents=True)
    candidate = root / 'temp' / '12345678-1234-1234-1234-123456789abc.upload'
    candidate.write_bytes(b'expired')
    database_path = tmp_path / 'database-is-absent.sqlite'
    engine = create_async_engine(f"sqlite+aiosqlite:///{database_path}")
    monkeypatch.setattr(cleanup, 'engine', engine)
    report = await cleanup.clean_storage(root, dry_run=True)
    assert not database_path.exists()
    assert candidate.exists()
    assert report['errors']
    assert not (root / '.dramaforge-storage.lock').exists()
    await engine.dispose()


@pytest.mark.asyncio
async def test_apply_requires_exclusive_storage_lock(tmp_path: Path) -> None:
    root = tmp_path / 'locked'
    (root / 'temp').mkdir(parents=True)
    candidate = root / 'temp' / '12345678-1234-1234-1234-123456789abc.upload'
    candidate.write_bytes(b'x')
    lock = StorageLock(root)
    assert lock.acquire()
    try:
        report = await cleanup.clean_storage(root, dry_run=False)
        assert candidate.exists()
        assert report['errors']
    finally:
        lock.release()


@pytest.mark.asyncio
async def test_cleanup_records_unlink_failure(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'unlink-failure'
    (root / 'temp').mkdir(parents=True)
    candidate = root / 'temp' / '12345678-1234-1234-1234-123456789abc.upload'
    candidate.write_bytes(b'expired')
    old = time.time() - 100
    os.utime(candidate, (old, old))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'unlink-failure.db'}")
    configure_sqlite_engine(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    monkeypatch.setattr(cleanup, 'engine', engine)

    async def version_ok(_engine):
        return None

    monkeypatch.setattr(cleanup, 'assert_database_current', version_ok)
    original_unlink = Path.unlink

    def fail_candidate(self: Path, *args, **kwargs) -> None:
        if self == candidate:
            raise OSError('simulated filesystem failure')
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', fail_candidate)
    report = await cleanup.clean_storage(root, temporary_retention_seconds=1, dry_run=False)
    assert candidate.exists()
    assert report['errors'] == [{'path': candidate.name, 'error': 'OSError'}]
    await engine.dispose()


def test_cleanup_cli_dry_run_and_apply_use_temporary_database(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    python = sys.executable
    database = tmp_path / 'maintenance.sqlite3'
    storage = tmp_path / 'maintenance-storage'
    temporary = storage / 'temp'
    temporary.mkdir(parents=True)
    candidate = temporary / '12345678-1234-1234-1234-123456789abc.upload'
    candidate.write_bytes(b'expired temp data')
    expired = time.time() - 172800
    os.utime(candidate, (expired, expired))
    env = {**os.environ, 'DF_DATABASE_URL': f'sqlite+aiosqlite:///{database}'}
    subprocess.run([python, '-m', 'alembic', 'upgrade', 'head'], cwd=project_root, env=env, check=True, capture_output=True, text=True)

    base = [python, '-m', 'app.storage.cleanup', '--json', '--storage-root', str(storage)]
    preview = subprocess.run([*base, '--dry-run'], cwd=project_root, env=env, check=True, capture_output=True, text=True)
    preview_report = json.loads(preview.stdout)
    assert candidate.exists()
    assert not (storage / '.dramaforge-storage.lock').exists()
    assert preview_report['dry_run'] is True
    assert preview_report['reclaimable_bytes'] == len(b'expired temp data')

    applied = subprocess.run([*base, '--apply'], cwd=project_root, env=env, check=True, capture_output=True, text=True)
    applied_report = json.loads(applied.stdout)
    assert not candidate.exists()
    assert applied_report['dry_run'] is False
    assert applied_report['reclaimed_bytes'] == len(b'expired temp data')
