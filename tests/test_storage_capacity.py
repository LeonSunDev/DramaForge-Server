import asyncio
from collections import namedtuple

from fastapi.testclient import TestClient
from sqlalchemy import select

from app import main
from app.config.settings import settings
from app.database import Asset

Usage=namedtuple('Usage','total used free')

def test_low_disk_space_rejects_upload_without_asset(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, 'min_free_bytes', 500)
    monkeypatch.setattr(main.shutil, 'disk_usage', lambda _path: Usage(1000, 900, 100))
    existing_id = 'eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee'
    existing_path = settings.storage_root / 'assets' / existing_id
    existing_path.parent.mkdir(parents=True, exist_ok=True)
    existing_path.write_bytes(b'previously stored bytes')

    async def register_existing() -> None:
        async with main.Session() as session:
            session.add(Asset(
                id=existing_id,
                filename='existing.png',
                media_type='image/png',
                path=str(existing_path),
                sha256='existing-hash',
                size=existing_path.stat().st_size,
            ))
            await session.commit()

    asyncio.run(register_existing())
    response=client.post('/v1/assets',headers={'Authorization':'Bearer test-secret'},files={'file':('a.png',b'content','image/png')})
    assert response.status_code == 507 and response.json()['detail']['code'] == 'STORAGE_CAPACITY_EXCEEDED'
    async def count() -> int:
        async with main.Session() as session: return len(list((await session.execute(select(Asset))).scalars()))
    assert asyncio.run(count()) == 1
    assert existing_path.read_bytes() == b'previously stored bytes'


def test_storage_status_uses_configured_storage_root(client: TestClient, monkeypatch, tmp_path) -> None:
    observed: list[str] = []

    def disk_usage(path):
        observed.append(str(path))
        return Usage(2000, 500, 1500)

    monkeypatch.setattr(settings, 'storage_root', tmp_path / 'actual-assets-root')
    monkeypatch.setattr(main.shutil, 'disk_usage', disk_usage)
    response = client.get('/v1/storage/status', headers={'Authorization': 'Bearer test-secret'})
    assert response.status_code == 200
    assert response.json() == {
        'total_bytes': 2000,
        'used_bytes': 500,
        'free_bytes': 1500,
        'used_percent': 25.0,
    }
    assert observed == [str(settings.storage_root)]
