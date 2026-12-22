from typing import Literal

from pydantic import BaseModel


class MediaMetadata(BaseModel):
    media_type: Literal['image', 'video', 'audio']
    mime_type: str
    format_name: str | None = None
    container_brand: str | None = None
    video_duration_seconds: float | None = None
    video_start_seconds: float | None = None
    audio_duration_seconds: float | None = None
    audio_start_seconds: float | None = None
    audio_codec_name: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    audio_minus_video_start_seconds: float | None = None
    audio_minus_video_end_seconds: float | None = None
    size_bytes: int
    sha256: str
    duration_seconds: float | None = None
    bit_rate: int | None = None
    width: int | None = None
    height: int | None = None
    codec_name: str | None = None
    pixel_format: str | None = None
    avg_frame_rate: str | None = None
    r_frame_rate: str | None = None
    time_base: str | None = None
    frame_count: int | None = None
    rotation: int | None = None
    sample_aspect_ratio: str | None = None
    display_aspect_ratio: str | None = None
    video_stream_count: int = 0
    audio_stream_count: int = 0
    has_audio: bool = False
    sample_rate: int | None = None
    channels: int | None = None
    channel_layout: str | None = None
    color_space: str | None = None
    color_transfer: str | None = None
    color_primaries: str | None = None
    color_mode: str | None = None
    has_alpha: bool | None = None
    animated: bool | None = None
