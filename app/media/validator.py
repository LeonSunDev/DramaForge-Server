import hashlib
from pathlib import Path

from app.media.image import validate_image
from app.media.probe import MediaProbeError, MediaProbeTimeout, ffprobe, media_metadata
from app.media.types import MediaMetadata


class MediaValidationError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)

async def validate_media(path: Path, declared_mime_type: str | None = None, declared_media_type: str | None = None, *, sha256: str | None = None, max_bytes: int = 1_073_741_824, max_image_pixels: int = 67_108_864, max_video_duration_seconds: float = 600, max_audio_duration_seconds: float = 3600, ffprobe_binary: str = 'ffprobe', probe_timeout_seconds: float = 30) -> MediaMetadata:
    if not path.is_file():
        raise MediaValidationError('INVALID_MEDIA', 'File does not exist')
    size = path.stat().st_size
    if not size:
        raise MediaValidationError('INVALID_MEDIA', 'File is empty')
    if size > max_bytes:
        raise MediaValidationError('FILE_TOO_LARGE', 'File exceeds configured size limit')
    digest = hashlib.sha256()
    if sha256 is None:
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        sha256 = digest.hexdigest()
    with path.open('rb') as source:
        signature = source.read(16)
    is_image_signature = signature.startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')) or (signature.startswith(b'RIFF') and signature[8:12] == b'WEBP')
    if is_image_signature:
        try:
            metadata = validate_image(path, sha256, max_image_pixels)
        except ValueError as exc:
            raise MediaValidationError(str(exc).split(':', 1)[0], str(exc).split(':', 1)[-1].strip()) from exc
    else:
        try:
            result = await ffprobe(path, ffprobe_binary, probe_timeout_seconds)
            metadata = MediaMetadata.model_validate(media_metadata(path, result, sha256))
        except FileNotFoundError as exc:
            raise MediaValidationError('MEDIA_TOOL_UNAVAILABLE', 'ffprobe is unavailable') from exc
        except MediaProbeTimeout as exc:
            raise MediaValidationError('MEDIA_PROBE_TIMEOUT', 'Media probing timed out') from exc
        except (MediaProbeError, ValueError) as exc:
            raise MediaValidationError('INVALID_MEDIA', 'Media could not be validated') from exc
        if metadata.mime_type == 'application/octet-stream':
            raise MediaValidationError('UNSUPPORTED_MEDIA_TYPE', 'Media container is unsupported')
        if metadata.media_type == 'video' and metadata.duration_seconds is not None and metadata.duration_seconds > max_video_duration_seconds:
            raise MediaValidationError('VIDEO_TOO_LONG', 'Video exceeds configured duration limit')
        if metadata.media_type == 'audio' and metadata.duration_seconds is not None and metadata.duration_seconds > max_audio_duration_seconds:
            raise MediaValidationError('AUDIO_TOO_LONG', 'Audio exceeds configured duration limit')
    if declared_media_type and declared_media_type != metadata.media_type:
        raise MediaValidationError('MEDIA_TYPE_MISMATCH', 'Declared media type conflicts with file contents')
    if declared_mime_type and declared_mime_type != 'application/octet-stream' and declared_mime_type.split(';')[0] != metadata.mime_type:
        raise MediaValidationError('MEDIA_TYPE_MISMATCH', 'Declared MIME type conflicts with file contents')
    return metadata
