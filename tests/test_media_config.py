from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.settings import Settings, load_settings


def test_yaml_media_values_and_environment_override(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / 'config.yaml'
    config.write_text('media:\n  ffmpeg_binary: ffmpeg-custom\n  ffprobe_binary: ffprobe-custom\n  max_upload_bytes: 2048\n  max_image_pixels: 2000\n  max_video_duration_seconds: 60\n  max_audio_duration_seconds: 120\n  probe_timeout_seconds: 5\n')
    monkeypatch.setenv('DF_CONFIG_FILE', str(config))
    configured = load_settings()
    assert configured.ffprobe_binary == 'ffprobe-custom' and configured.max_upload_bytes == 2048
    monkeypatch.setenv('DF_MAX_UPLOAD_BYTES', '4096')
    assert load_settings().max_upload_bytes == 4096

def test_invalid_media_limits_rejected() -> None:
    with pytest.raises(ValidationError): Settings(_env_file=None, max_upload_bytes=0)
    with pytest.raises(ValidationError): Settings(_env_file=None, max_image_pixels=-1)
