import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.media.types import MediaMetadata

ALLOWED_FORMATS = {'JPEG': 'image/jpeg', 'PNG': 'image/png', 'WEBP': 'image/webp'}


def validate_image(path: Path, sha256: str, max_pixels: int = 67_108_864) -> MediaMetadata:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError('INVALID_MEDIA: image is missing or empty')
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise ValueError('UNSUPPORTED_MEDIA_TYPE: image format is not supported')
                if image.width * image.height > max_pixels:
                    raise ValueError('IMAGE_TOO_LARGE: image exceeds pixel limit')
                image.verify()
            with Image.open(path) as image:
                image.load()
                count = int(getattr(image, 'n_frames', 1))
                image_format = image.format or ''
                if image_format not in ALLOWED_FORMATS:
                    raise ValueError('UNSUPPORTED_MEDIA_TYPE: image format is not supported')
                return MediaMetadata(media_type='image', mime_type=ALLOWED_FORMATS[image_format], size_bytes=path.stat().st_size, sha256=sha256, width=image.width, height=image.height, format_name=image.format, color_mode=image.mode, has_alpha='A' in image.getbands() or 'transparency' in image.info, animated=bool(getattr(image, 'is_animated', False)), frame_count=count)
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('INVALID_MEDIA: image decode failed') from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit
