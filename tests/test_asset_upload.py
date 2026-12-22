import hashlib
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

AUTH = {'Authorization': 'Bearer test-secret'}

def test_upload_png_metadata_dedup_and_download(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / 'tiny.png'
    Image.new('RGBA', (13, 7), (1, 2, 3, 255)).save(path)
    content = path.read_bytes()
    response = client.post('/v1/assets', headers=AUTH, files={'file': ('tiny.png', content, 'image/png')})
    assert response.status_code == 200, response.text
    asset = response.json()
    assert asset['metadata']['width'] == 13 and asset['metadata']['height'] == 7
    assert asset['validation_status'] == 'valid' and asset['validation_level'] == 'structural'
    assert client.get(f"/v1/assets/{asset['id']}", headers=AUTH).json()['metadata']['mime_type'] == 'image/png'
    assert client.get(f"/v1/assets/{asset['id']}/content", headers=AUTH).content == content
    assert asset['sha256'] == hashlib.sha256(content).hexdigest()
    duplicate = client.post('/v1/assets', headers=AUTH, files={'file': ('different.png', content, 'image/png')})
    assert duplicate.json()['id'] == asset['id'] and duplicate.json()['deduplicated'] is True

def test_upload_video_and_audio_metadata(client: TestClient, tmp_path: Path) -> None:
    video = tmp_path / 'clip.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc=size=80x60:rate=24','-t','1','-c:v','mpeg4',str(video)], check=True, capture_output=True)
    uploaded = client.post('/v1/assets', headers=AUTH, files={'file': ('clip.mp4', video.read_bytes(), 'video/mp4')})
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()['metadata']['width'] == 80
    assert uploaded.json()['metadata']['has_audio'] is False
    wav = tmp_path / 'a.wav'
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','sine=sample_rate=16000','-t','1',str(wav)], check=True, capture_output=True)
    audio = client.post('/v1/assets', headers=AUTH, files={'file': ('a.wav', wav.read_bytes(), 'audio/wav')})
    assert audio.status_code == 200 and audio.json()['metadata']['sample_rate'] == 16000
