import json
import os
import sqlite3
import subprocess
from pathlib import Path

from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import create_async_engine

from app.database import Base
from app.database.revisions import expected_heads

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv' / 'bin' / 'python'


def alembic(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}"
    env = {**os.environ, 'DF_DATABASE_URL': url}
    return subprocess.run([str(PYTHON), '-m', 'alembic', *args], cwd=ROOT, env=env, text=True, capture_output=True, check=True)


def test_fresh_database_migration_and_head(tmp_path: Path) -> None:
    alembic(tmp_path, 'upgrade', 'head')
    current = alembic(tmp_path, 'current')
    assert next(iter(expected_heads())) in current.stdout
    with sqlite3.connect(tmp_path / 'migration-test.sqlite3') as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {'assets', 'asset_derivations', 'model_registry', 'jobs', 'job_events', 'gpu_leases', 'alembic_version'} <= tables


def test_repeated_upgrade_preserves_rows(tmp_path: Path) -> None:
    alembic(tmp_path, 'upgrade', 'head')
    db = tmp_path / 'migration-test.sqlite3'
    with sqlite3.connect(db) as connection:
        connection.execute("INSERT INTO assets(id,filename,media_type,path,sha256,size,protected,metadata_json,created_at) VALUES('a','a.png','image/png','/tmp/a','hash',1,1,'{}','2026-01-01')")
        connection.commit()
    alembic(tmp_path, 'upgrade', 'head')
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT filename FROM assets WHERE id='a'").fetchone() == ('a.png',)


def test_migration_schema_matches_metadata(tmp_path: Path) -> None:
    alembic(tmp_path, 'upgrade', 'head')
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}")
    async def tables() -> set[str]:
        async with engine.connect() as connection:
            return await connection.run_sync(lambda sync: set(inspect(sync).get_table_names()) - {'alembic_version'})
    import asyncio
    assert asyncio.run(tables()) == set(Base.metadata.tables)
    asyncio.run(engine.dispose())


def test_scheduler_migration_preserves_legacy_jobs_and_asset_references(tmp_path: Path) -> None:
    alembic(tmp_path, "upgrade", "6c89db76b265")
    db = tmp_path / "migration-test.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute(
            "INSERT INTO assets(id,filename,media_type,path,sha256,size,protected,metadata_json,created_at) "
            "VALUES('asset','a.png','image/png','/tmp/a','hash',1,1,'{}','2026-01-01')"
        )
        connection.execute(
            "INSERT INTO jobs(id,type,model_id,status,priority,snapshot,idempotency_key,"
            "source_asset_id,output_asset_id,attempts,created_at) "
            "VALUES('job','mock','mock-test-only','completed',0,?,'legacy','asset','asset',2,'2026-01-01')",
            (json.dumps({"seed": 42}),),
        )
        connection.execute(
            "INSERT INTO job_events(id,job_id,status,message,created_at) "
            "VALUES('event','job','completed','historical completion','2026-01-01')"
        )
    alembic(tmp_path, "upgrade", "head")
    with sqlite3.connect(db) as connection:
        snapshot, parameters, status, attempts = connection.execute(
            "SELECT snapshot,parameters,status,attempts FROM jobs WHERE id='job'"
        ).fetchone()
        assert json.loads(snapshot) == json.loads(parameters) == {"seed": 42}
        assert (status, attempts) == ("completed", 2)
        assert connection.execute("SELECT * FROM job_input_assets").fetchall() == [("job", "asset")]
        assert connection.execute("SELECT * FROM job_output_assets").fetchall() == [("job", "asset")]
        assert connection.execute("SELECT message FROM job_events").fetchone() == ("historical completion",)
        assert connection.execute("SELECT COUNT(*) FROM job_attempts").fetchone() == (0,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_gpu_lease_migration_preserves_legacy_row_as_blocked(tmp_path: Path) -> None:
    alembic(tmp_path, "upgrade", "bac813fb4e12")
    db = tmp_path / "migration-test.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute(
            "INSERT INTO jobs(id,type,model_id,status,priority,snapshot,attempts,created_at) "
            "VALUES('old-job','mock','mock','running',0,'{}',1,'2026-01-01')"
        )
        connection.execute(
            "INSERT INTO gpu_leases(id,device_id,job_id,acquired_at) "
            "VALUES('old-lease',0,'old-job','2026-01-01')"
        )
    alembic(tmp_path, "upgrade", "head")
    with sqlite3.connect(db) as connection:
        assert connection.execute(
            "SELECT id, job_id, gpu_uuid, status, reason FROM gpu_leases"
        ).fetchone() == ("old-lease", "old-job", None, "blocked", "LEGACY_LEASE_UNCONFIRMED")
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        indexes = {row[1] for row in connection.execute("PRAGMA index_list(gpu_leases)") if row[2]}
        assert {"uq_gpu_leases_device_held", "uq_gpu_leases_attempt_held"} <= indexes
