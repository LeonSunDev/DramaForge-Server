import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database import Asset, Base, Job, configure_sqlite_engine
from app.database.repositories import AssetRepository, JobRepository


@pytest.mark.asyncio
async def test_repositories_commit_and_persist(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'repo.sqlite3'}")
    configure_sqlite_engine(engine)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session, session.begin():
        asset = await AssetRepository(session).add(Asset(filename='x.png', media_type='image/png', path='/x', sha256='x', size=1))
        job = await JobRepository(session).add(Job(type='mock', model_id='m', snapshot={}, source_asset_id=asset.id))
        asset_id, job_id = asset.id, job.id
    async with session_factory() as session:
        assert (await AssetRepository(session).get(asset_id)).filename == 'x.png'
        assert (await JobRepository(session).get(job_id)).source_asset_id == asset_id
    await engine.dispose()


@pytest.mark.asyncio
async def test_transaction_rollback_and_unique_constraint(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'rollback.sqlite3'}")
    configure_sqlite_engine(engine)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        with pytest.raises(RuntimeError):
            async with session.begin():
                session.add(Asset(filename='r', media_type='image/png', path='/rollback', sha256='r', size=1))
                raise RuntimeError('rollback')
    async with factory() as session:
        assert await AssetRepository(session).by_hash('r') is None
        session.add_all([Asset(filename='a', media_type='image/png', path='/same', sha256='a', size=1), Asset(filename='b', media_type='image/png', path='/same', sha256='b', size=1)])
        with pytest.raises(IntegrityError):
            await session.commit()
    await engine.dispose()
