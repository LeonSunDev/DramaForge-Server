import json
import subprocess
from pathlib import Path

import pytest

from app.media import probe
from app.media.probe import (
    MediaProbeError,
    MediaProbeTimeout,
    ffprobe,
    media_metadata,
    optional_float,
)


def generate(path: Path, args: list[str]) -> None:
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *args, str(path)], check=True, capture_output=True)

@pytest.mark.asyncio
async def test_real_video_and_audio_probe(tmp_path: Path) -> None:
    video = tmp_path / 'clip.mp4'
    generate(video, ['-f', 'lavfi', '-i', 'testsrc=size=96x64:rate=24000/1001', '-t', '1', '-c:v', 'mpeg4'])
    metadata = media_metadata(video, await ffprobe(video), 'hash')
    assert metadata['media_type'] == 'video' and metadata['width'] == 96
    assert metadata['avg_frame_rate'] == '24000/1001' and metadata['audio_stream_count'] == 0
    audio = tmp_path / 'sample.wav'
    generate(audio, ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000', '-t', '1'])
    audio_data = media_metadata(audio, await ffprobe(audio), 'hash')
    assert audio_data['media_type'] == 'audio' and audio_data['sample_rate'] == 16000

@pytest.mark.asyncio
async def test_probe_failure_modes(tmp_path: Path) -> None:
    broken = tmp_path / 'bad.mp4'; broken.write_text('bad')
    with pytest.raises(MediaProbeError): await ffprobe(broken)
    with pytest.raises(FileNotFoundError): await ffprobe(broken, 'missing-probe')
    with pytest.raises(MediaProbeTimeout): await ffprobe(broken, timeout=0.000001)
    assert optional_float('0/0') is None and optional_float('N/A') is None


@pytest.mark.asyncio
async def test_video_with_multiple_audio_tracks_and_fractional_rate(tmp_path: Path) -> None:
    video = tmp_path / 'multi-track.mp4'
    generate(
        video,
        [
            '-f', 'lavfi', '-i', 'testsrc=size=96x64:rate=24000/1001',
            '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000',
            '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=16000',
            '-t', '1', '-map', '0:v:0', '-map', '1:a:0', '-map', '2:a:0',
            '-c:v', 'mpeg4', '-c:a', 'aac', '-shortest',
        ],
    )
    metadata = media_metadata(video, await ffprobe(video), 'hash')
    assert metadata['media_type'] == 'video'
    assert metadata['video_stream_count'] == 1
    assert metadata['audio_stream_count'] == 2 and metadata['has_audio'] is True
    assert metadata['avg_frame_rate'] == '24000/1001'
    assert metadata['frame_count'] is None or metadata['frame_count'] > 0


@pytest.mark.asyncio
async def test_audio_only_m4a_and_attached_cover_are_audio(tmp_path: Path) -> None:
    audio = tmp_path / 'audio-only.m4a'
    generate(audio, ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000', '-t', '1', '-c:a', 'aac'])
    audio_metadata = media_metadata(audio, await ffprobe(audio), 'hash')
    assert audio_metadata['media_type'] == 'audio'
    assert audio_metadata['mime_type'] == 'audio/mp4'
    assert audio_metadata['sample_rate'] == 16000

    from PIL import Image

    cover = tmp_path / 'cover.png'
    Image.new('RGB', (16, 16), 'red').save(cover)
    wav = tmp_path / 'cover-source.wav'
    generate(wav, ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000', '-t', '1'])
    tagged = tmp_path / 'cover.mp3'
    generate(
        tagged,
        [
            '-i', str(wav), '-i', str(cover), '-map', '0:a', '-map', '1:v',
            '-c:a', 'libmp3lame', '-c:v', 'copy', '-disposition:v:0', 'attached_pic',
            '-id3v2_version', '3',
        ],
    )
    streams = (await ffprobe(tagged))['streams']
    assert any(stream.get('disposition', {}).get('attached_pic') == 1 for stream in streams)
    tagged_metadata = media_metadata(tagged, {'streams': streams, 'format': {'format_name': 'mp3'}}, 'hash')
    assert tagged_metadata['media_type'] == 'audio'
    assert tagged_metadata['video_stream_count'] == 0


@pytest.mark.asyncio
async def test_probe_invalid_json_and_missing_stream_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / 'placeholder.bin'
    media.write_bytes(b'x')

    class FakeProcess:
        returncode = 0

        def __init__(self, output: bytes) -> None:
            self.output = output

        async def communicate(self) -> tuple[bytes, bytes]:
            return self.output, b''

    current_output = b'{broken-json'

    async def create_process(*_args: object, **_kwargs: object) -> FakeProcess:
        return FakeProcess(current_output)

    monkeypatch.setattr(probe.shutil, 'which', lambda _binary: '/usr/bin/ffprobe')
    monkeypatch.setattr(probe.asyncio, 'create_subprocess_exec', create_process)
    with pytest.raises(MediaProbeError, match='invalid JSON'):
        await ffprobe(media)

    current_output = json.dumps({'streams': [{'codec_type': 'video'}]}).encode()
    metadata = media_metadata(media, await ffprobe(media), 'hash')
    assert metadata['width'] is None
    assert metadata['height'] is None
    assert metadata['duration_seconds'] is None
    assert metadata['frame_count'] is None
