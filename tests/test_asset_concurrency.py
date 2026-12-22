import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from app import main
from app.config.settings import settings
from app.database import Asset


def test_parallel_same_content_uploads_share_one_asset(client: TestClient, tmp_path: Path) -> None:
    image = tmp_path / 'same.png'
    Image.new('RGB', (80, 70), 'purple').save(image)
    payload = image.read_bytes()
    def send(_: int):
        return client.post('/v1/assets', headers={'Authorization': 'Bearer test-secret'}, files={'file': ('same.png', payload, 'image/png')})
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(send, range(8)))
    assert all(response.status_code == 200 for response in responses), [response.text for response in responses]
    assert len({response.json()['id'] for response in responses}) == 1
    async def check() -> None:
        async with main.Session() as session:
            records = list((await session.execute(select(Asset).where(Asset.sha256 == responses[0].json()['sha256']))).scalars())
            assert len(records) == 1 and Path(records[0].path).read_bytes() == payload
    asyncio.run(check())
    assert list((settings.storage_root / 'temp').glob('*.upload')) == []
