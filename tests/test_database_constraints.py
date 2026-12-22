from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database import (
    Asset,
    AssetDerivation,
    Base,
    Job,
    configure_sqlite_engine,
)


@pytest.mark.asyncio
async def test_sqlite_foreign_keys_reject_invalid_derivation_and_rollback(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'fk.sqlite'}")
    configure_sqlite_engine(engine)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        source = Asset(
            filename="source.png", media_type="image/png", path="/source.png", sha256="source", size=1
        )
        output = Asset(
            filename="output.png", media_type="image/png", path="/output.png", sha256="output", size=1
        )
        job = Job(type="mock", model_id="mock", status="completed", snapshot={})
        session.add_all([source, output, job])
        await session.commit()
        source_id, output_id, job_id = source.id, output.id, job.id

        invalid_relations = (
            AssetDerivation(source_asset_id="missing-source", derived_asset_id=output_id, kind="edit"),
            AssetDerivation(source_asset_id=source_id, derived_asset_id="missing-output", kind="edit"),
            AssetDerivation(
                source_asset_id=source_id,
                derived_asset_id=output_id,
                kind="edit",
                job_id="missing-job",
            ),
        )
        for relation in invalid_relations:
            session.add(relation)
            with pytest.raises(IntegrityError):
                await session.commit()
            await session.rollback()
            assert await session.scalar(select(func.count()).select_from(AssetDerivation)) == 0

        session.add(
            AssetDerivation(
                source_asset_id=source_id,
                derived_asset_id=output_id,
                kind="edit",
                job_id=job_id,
            )
        )
        await session.commit()
        assert await session.scalar(select(func.count()).select_from(AssetDerivation)) == 1

    await engine.dispose()
