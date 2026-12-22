import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.database import Asset
from app.services.asset_service import AssetService


def make_video(path: Path, color: str) -> None:
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',f'color=c={color}:s=64x48:r=12','-t','1','-c:v','mpeg4',str(path)], check=True, capture_output=True)

@pytest.mark.asyncio
async def test_register_derived_asset_full_flow(client: TestClient, tmp_path: Path) -> None:
    src_file = tmp_path / 'source.mp4'; make_video(src_file, 'red')
    response = client.post('/v1/assets', headers={'Authorization':'Bearer test-secret'}, files={'file':('source.mp4',src_file.read_bytes(),'video/mp4')})
    assert response.status_code == 200
    source_id = response.json()['id']; original_hash = response.json()['sha256']
    work = main.settings.storage_root / 'jobs' / 'test-job'; work.mkdir(parents=True)
    output = work / 'restored.mp4'; make_video(output, 'blue')
    async with main.Session() as session:
        result = await AssetService(session).register_derived_asset(source_id, output, 'face_repair', parameters={'denoise': 0.65})
        assert result.unchanged is False and result.relation is not None
        assert result.output.metadata_json['width'] == 64 and result.relation.parameters == {'denoise': 0.65}
    async with main.Session() as session:
        source = await session.get(Asset, source_id)
        assert source.sha256 == original_hash and Path(source.path).read_bytes() == src_file.read_bytes()

@pytest.mark.asyncio
async def test_register_unchanged_and_reject_external_path(client: TestClient, tmp_path: Path) -> None:
    pic = tmp_path / 'source.png'; Image.new('RGB',(8,8),'green').save(pic)
    uploaded = client.post('/v1/assets',headers={'Authorization':'Bearer test-secret'},files={'file':('source.png',pic.read_bytes(),'image/png')}).json()
    work = main.settings.storage_root / 'jobs' / 'same'; work.mkdir(parents=True)
    same = work / 'same.png'; shutil.copyfile(main.settings.storage_root / 'assets' / uploaded['id'], same)
    async with main.Session() as session:
        result = await AssetService(session).register_derived_asset(uploaded['id'], same, 'image_edit')
        assert result.unchanged and result.relation is None and result.source.id == result.output.id
    with pytest.raises(ValueError):
        async with main.Session() as session:
            await AssetService(session).register_derived_asset(uploaded['id'], pic, 'image_edit')
