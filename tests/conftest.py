from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import main
from app.config.settings import settings
from app.database import Base, configure_sqlite_engine
from app.database.revisions import expected_heads
from app.gpu.monitor import GpuSnapshot


class NoGpuMonitor:
    async def snapshot(self, *, fresh: bool = False) -> GpuSnapshot:
        return GpuSnapshot(False, (), datetime.now(UTC), "NVML_UNAVAILABLE")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    database_path = tmp_path / 'isolated-test.sqlite3'
    asset_path = tmp_path / 'assets'
    test_engine = create_async_engine(f'sqlite+aiosqlite:///{database_path}')
    configure_sqlite_engine(test_engine)
    test_session = async_sessionmaker(test_engine, expire_on_commit=False)

    async def initialize_test_database() -> None:
        asset_path.mkdir(parents=True, exist_ok=True)
        async with test_engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            await connection.exec_driver_sql('CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)')
            head = next(iter(expected_heads()))
            await connection.exec_driver_sql('INSERT OR IGNORE INTO alembic_version(version_num) VALUES (?)', (head,))

    monkeypatch.setattr(main, 'Session', test_session)
    monkeypatch.setattr(main, 'init_db', initialize_test_database)
    monkeypatch.setattr(main, 'engine', test_engine)
    monkeypatch.setattr(settings, 'storage_root', asset_path)
    monkeypatch.setattr(settings, 'api_key', 'test-secret')
    monkeypatch.setattr(settings, 'environment', 'test')
    with TestClient(main.create_app(gpu_monitor=NoGpuMonitor())) as test_client:
        yield test_client
