import pytest
from fastapi.testclient import TestClient

from app import main
from app.database import Asset
from app.services.asset_service import AssetService


@pytest.mark.asyncio
async def test_derivation_links_and_cycle_protection(client: TestClient) -> None:
    async with main.Session() as session:
        a, b, c = [Asset(filename=x, media_type='image/png', path=f'/{x}', sha256=x, size=1, protected=False) for x in 'abc']
        session.add_all([a, b, c]); await session.commit()
        service = AssetService(session)
        first = await service.link_derivation(a.id, b.id, 'image_edit', parameters={'seed': 5})
        await session.commit()
        await service.link_derivation(b.id, c.id, 'transcoding'); await session.commit()
        assert first.parameters == {'seed': 5} and len(await service.get_derivations(a.id)) == 1
        assert len(await service.get_sources(c.id)) == 1
        with pytest.raises(ValueError, match='cycle'): await service.link_derivation(c.id, a.id, 'image_edit')
        with pytest.raises(ValueError, match='Duplicate'): await service.link_derivation(a.id, b.id, 'image_edit')
    response = client.get(f'/v1/assets/{a.id}/derivations', headers={'Authorization': 'Bearer test-secret'})
    assert response.status_code == 200 and response.json()['items'][0]['parameters'] == {'seed': 5}

@pytest.mark.asyncio
async def test_concurrent_reverse_links_cannot_create_cycle(client: TestClient) -> None:
    import asyncio

    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from app.database import Asset, AssetDerivation
    async with main.Session() as seed:
        left = Asset(filename='left', media_type='image/png', path='/left', sha256='left', size=1, protected=False)
        right = Asset(filename='right', media_type='image/png', path='/right', sha256='right', size=1, protected=False)
        seed.add_all([left, right]); await seed.commit()
        left_id, right_id = left.id, right.id
    async def attempt(source: str, output: str) -> bool:
        async with main.Session() as session:
            try:
                await AssetService(session).link_derivation(source, output, 'edit')
                await session.commit()
                return True
            except (SQLAlchemyError, ValueError):
                await session.rollback()
                return False
    outcomes = await asyncio.gather(attempt(left_id, right_id), attempt(right_id, left_id))
    assert sum(outcomes) == 1
    async with main.Session() as check:
        rows = list((await check.execute(select(AssetDerivation))).scalars())
        assert len(rows) == 1
