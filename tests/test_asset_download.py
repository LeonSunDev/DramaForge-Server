from fastapi.testclient import TestClient
from PIL import Image

AUTH = {'Authorization': 'Bearer test-secret'}
def test_range_download_forms(client: TestClient, tmp_path) -> None:
    path = tmp_path / 'x.png'; Image.new('RGB', (20, 10), 'red').save(path); raw = path.read_bytes()
    uploaded = client.post('/v1/assets', headers=AUTH, files={'file': ('x.png', raw, 'image/png')}).json()
    url = f"/v1/assets/{uploaded['id']}/content"
    full = client.get(url, headers=AUTH)
    assert full.status_code == 200 and full.content == raw and full.headers['accept-ranges'] == 'bytes'
    partial = client.get(url, headers={**AUTH, 'Range': 'bytes=0-9'})
    assert partial.status_code == 206 and partial.content == raw[:10]
    assert partial.headers['content-range'] == f'bytes 0-9/{len(raw)}' and partial.headers['content-length'] == '10'
    assert client.get(url, headers={**AUTH, 'Range': 'bytes=5-'}).content == raw[5:]
    assert client.get(url, headers={**AUTH, 'Range': 'bytes=-7'}).content == raw[-7:]
    invalid = client.get(url, headers={**AUTH, 'Range': f'bytes={len(raw)}-'})
    assert invalid.status_code == 416 and invalid.headers['content-range'] == f'bytes */{len(raw)}'
