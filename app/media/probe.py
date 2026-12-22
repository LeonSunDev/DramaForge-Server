import asyncio
import json
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any


class MediaProbeError(ValueError):
    pass

class MediaProbeTimeout(MediaProbeError):
    pass

def optional_int(value: Any) -> int | None:
    try:
        if value in (None, '', 'N/A', '0/0'):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None

def optional_float(value: Any) -> float | None:
    try:
        if value in (None, '', 'N/A', '0/0'):
            return None
        return float(Fraction(str(value)))
    except (TypeError, ValueError, ZeroDivisionError):
        return None

async def ffprobe(path: Path, binary: str = 'ffprobe', timeout: float = 30, *, count_video_frames: bool = False) -> dict[str, Any]:
    executable = shutil.which(binary)
    if executable is None:
        raise FileNotFoundError('ffprobe executable is unavailable')
    options = (
        ('-select_streams', 'V:0', '-count_frames', '-show_entries', 'stream=nb_read_frames')
        if count_video_frames else ('-show_format', '-show_streams')
    )
    process = await asyncio.create_subprocess_exec(
        executable, '-v', 'error', '-protocol_whitelist', 'file',
        '-format_whitelist', 'mov,matroska,webm,wav,mp3,aac,flac',
        *options, '-of', 'json', str(path.resolve()),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.communicate()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise MediaProbeTimeout('ffprobe timed out') from exc
    if process.returncode != 0:
        raise MediaProbeError(stderr.decode(errors='replace')[:400])
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError('ffprobe returned invalid JSON') from exc
    if not isinstance(result, dict) or not isinstance(result.get('streams'), list):
        raise MediaProbeError('ffprobe output is missing streams')
    return result


def media_metadata(path: Path, data: dict[str, Any], sha256: str) -> dict[str, Any]:
    streams = data.get('streams', [])
    videos = [s for s in streams if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic', 0)]
    audios = [s for s in streams if s.get('codec_type') == 'audio']
    if videos:
        stream = videos[0]
        media_type = 'video'
        mime = _mime_for_format(data.get('format', {}).get('format_name', ''), 'video')
    elif audios:
        stream = audios[0]
        media_type = 'audio'
        mime = _mime_for_format(data.get('format', {}).get('format_name', ''), 'audio')
    else:
        raise MediaProbeError('No supported audio or video stream found')
    fmt = data.get('format') or {}
    tags = stream.get('tags') or {}
    audio = audios[0] if audios else {}
    video_duration = optional_float(videos[0].get('duration')) if videos else None
    video_start = optional_float(videos[0].get('start_time')) if videos else None
    audio_duration = optional_float(audio.get('duration'))
    audio_start = optional_float(audio.get('start_time'))
    start_delta = audio_start - video_start if audio_start is not None and video_start is not None else None
    end_delta = (
        start_delta + audio_duration - video_duration
        if start_delta is not None and audio_duration is not None and video_duration is not None else None
    )
    rotation = optional_int((stream.get('side_data_list') or [{}])[0].get('rotation'))
    if rotation is None:
        rotation = optional_int(tags.get('rotate'))
    return {
        'media_type': media_type, 'mime_type': mime, 'format_name': fmt.get('format_name'),
        'container_brand': (fmt.get('tags') or {}).get('major_brand'),
        'video_duration_seconds': video_duration, 'video_start_seconds': video_start,
        'audio_duration_seconds': audio_duration, 'audio_start_seconds': audio_start,
        'audio_codec_name': audio.get('codec_name'), 'audio_sample_rate': optional_int(audio.get('sample_rate')),
        'audio_channels': optional_int(audio.get('channels')),
        'audio_minus_video_start_seconds': start_delta, 'audio_minus_video_end_seconds': end_delta,
        'size_bytes': optional_int(fmt.get('size')) or path.stat().st_size, 'sha256': sha256,
        'duration_seconds': optional_float(stream.get('duration') or fmt.get('duration')),
        'bit_rate': optional_int(stream.get('bit_rate') or fmt.get('bit_rate')),
        'width': optional_int(stream.get('width')), 'height': optional_int(stream.get('height')),
        'codec_name': stream.get('codec_name'), 'pixel_format': stream.get('pix_fmt'),
        'avg_frame_rate': _rate(stream.get('avg_frame_rate')), 'r_frame_rate': _rate(stream.get('r_frame_rate')),
        'time_base': stream.get('time_base'), 'frame_count': optional_int(stream.get('nb_frames')),
        'rotation': rotation, 'sample_aspect_ratio': stream.get('sample_aspect_ratio'),
        'display_aspect_ratio': stream.get('display_aspect_ratio'), 'video_stream_count': len(videos),
        'audio_stream_count': len(audios), 'has_audio': bool(audios),
        'sample_rate': optional_int(stream.get('sample_rate')), 'channels': optional_int(stream.get('channels')),
        'channel_layout': stream.get('channel_layout'), 'color_space': stream.get('color_space'),
        'color_transfer': stream.get('color_transfer'), 'color_primaries': stream.get('color_primaries'),
    }


def _rate(value: Any) -> str | None:
    if not isinstance(value, str) or value in {'', 'N/A', '0/0'}:
        return None
    try:
        rate = Fraction(value)
        return str(rate) if rate.denominator else None
    except (ValueError, ZeroDivisionError):
        return None


def _mime_for_format(format_name: str, media_type: str) -> str:
    names = set(format_name.split(','))
    if media_type == 'video':
        if names & {'mov', 'mp4', 'm4a', '3gp', '3g2', 'mj2'}:
            return 'video/mp4'
        if 'matroska' in names or 'webm' in names:
            return 'video/webm' if 'webm' in names else 'video/x-matroska'
    if media_type == 'audio':
        if 'wav' in names: return 'audio/wav'
        if names & {'mp3', 'mp2'}: return 'audio/mpeg'
        if 'flac' in names: return 'audio/flac'
        if names & {'mov', 'mp4', 'm4a'}: return 'audio/mp4'
        if 'aac' in names: return 'audio/aac'
    return 'application/octet-stream'
