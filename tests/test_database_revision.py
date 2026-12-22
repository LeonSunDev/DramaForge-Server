import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.database.revisions import assert_database_current, expected_heads


@pytest.mark.asyncio
async def test_revision_checker_accepts_head_rejects_unknown_and_missing(tmp_path) -> None:
    engine=create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'revision.sqlite'}")
    async with engine.begin() as conn:
        await conn.exec_driver_sql('CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)')
        await conn.exec_driver_sql('INSERT INTO alembic_version(version_num) VALUES (?)',(next(iter(expected_heads())),))
    await assert_database_current(engine)
    async with engine.begin() as conn: await conn.exec_driver_sql('UPDATE alembic_version SET version_num=?',('c62693b09732',))
    with pytest.raises(RuntimeError, match='revision mismatch'): await assert_database_current(engine)
    async with engine.begin() as conn: await conn.exec_driver_sql('UPDATE alembic_version SET version_num=?',('unknown',))
    with pytest.raises(RuntimeError, match='revision mismatch'): await assert_database_current(engine)
    async with engine.begin() as conn: await conn.exec_driver_sql('DROP TABLE alembic_version')
    with pytest.raises(RuntimeError): await assert_database_current(engine)
    await engine.dispose()
