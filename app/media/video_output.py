from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from app.media.probe import MediaProbeError, ffprobe, optional_int
from app.media.types import MediaMetadata
from app.media.validator import MediaValidationError


@dataclass(frozen=True)
class VideoOutput:
    width: int
    height: int
    frames: int | None
    fps: int | str | None
    audio_mode: str
    expected_audio_stream_count: int | None = None
    expected_duration_seconds: float | None = None

    async def validate(self, path: Path, metadata: MediaMetadata, binary: str, timeout: float) -> MediaMetadata:
        def invalid(message: str) -> MediaValidationError:
            return MediaValidationError("VIDEO_OUTPUT_INVALID", message)

        if (
            metadata.video_stream_count != 1 or metadata.mime_type != "video/mp4"
            or not metadata.container_brand or metadata.container_brand.startswith(("qt", "3g"))
            or metadata.codec_name != "h264"
        ):
            raise invalid("Expected an H.264 MP4 with one real video stream")
        if (metadata.width, metadata.height) != (self.width, self.height) or metadata.rotation not in (0, None):
            raise invalid("Output video dimensions differ from the executed request")
        if self.fps is not None and metadata.avg_frame_rate != str(self.fps):
            raise invalid("Output video frame rate differs from the fixed model frame rate")
        duration = metadata.video_duration_seconds
        if self.expected_duration_seconds is not None:
            tolerance = 1 / float(Fraction(str(self.fps))) if self.fps is not None else 0.05
            if duration is None or abs(duration - self.expected_duration_seconds) > tolerance + 0.001:
                raise invalid("Output video duration differs from the source timeline")
        elif self.frames is not None and self.fps is not None:
            fps_value = float(Fraction(str(self.fps)))
            if duration is None or abs(duration - self.frames / fps_value) > 1 / fps_value + 0.001:
                raise invalid("Output video stream duration differs from the executed timeline")
        frames = metadata.frame_count
        if frames is None:
            try:
                count = await ffprobe(path, binary, timeout, count_video_frames=True)
            except (OSError, MediaProbeError) as exc:
                raise invalid("Could not count output video frames") from exc
            frames = optional_int(count["streams"][0].get("nb_read_frames")) if count["streams"] else None
        if self.frames is not None and frames != self.frames:
            raise invalid("Output video frame count differs from the executed request")
        expected_audio = self.expected_audio_stream_count
        if expected_audio is None:
            expected_audio = int(self.audio_mode != "none")
        if metadata.audio_stream_count != expected_audio:
            raise invalid("Output audio stream count contradicts the requested audio mode")
        if expected_audio and not (metadata.audio_codec_name and metadata.audio_sample_rate and metadata.audio_channels):
            raise invalid("Output audio stream is missing codec, sampling rate or channels")
        return metadata.model_copy(update={"frame_count": frames})
