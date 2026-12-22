import asyncio
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app.media.validator import MediaValidationError, validate_media


@pytest.mark.asyncio
async def test_real_content_and_mime_validation(tmp_path: Path) -> None:
    picture = tmp_path / 'fake.mp4'; Image.new('RGB', (10, 9)).save(picture, format='PNG')
    metadata = await validate_media(picture, declared_mime_type='application/octet-stream')
    assert metadata.media_type == 'image' and metadata.mime_type == 'image/png'
    with pytest.raises(MediaValidationError): await validate_media(picture, declared_media_type='video')

@pytest.mark.asyncio
async def test_real_video_and_duration_limit(tmp_path: Path) -> None:
    video = tmp_path / 'clip.mp4'
    command = ['ffmpeg','-v','error','-y','-f','lavfi','-i','color=c=blue:s=64x48:r=24','-t','1','-c:v','mpeg4',str(video)]
    await asyncio.to_thread(subprocess.run, command, check=True, capture_output=True)
    result = await validate_media(video, declared_media_type='video')
    assert result.width == 64 and result.has_audio is False
    with pytest.raises(MediaValidationError) as error: await validate_media(video, max_video_duration_seconds=0.1)
    assert error.value.code == 'VIDEO_TOO_LONG'
