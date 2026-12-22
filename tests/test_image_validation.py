from pathlib import Path

import pytest
from PIL import Image

from app.media.image import validate_image


@pytest.mark.parametrize(('fmt', 'mode'), [('PNG', 'RGBA'), ('JPEG', 'RGB'), ('WEBP', 'RGB')])
def test_real_image_decode(tmp_path: Path, fmt: str, mode: str) -> None:
    path = tmp_path / 'image.bin'
    color = (10, 20, 30, 255) if mode == 'RGBA' else (10, 20, 30)
    Image.new(mode, (12, 8), color).save(path, format=fmt)
    result = validate_image(path, 'digest')
    assert (result.width, result.height, result.format_name) == (12, 8, fmt)
    assert result.has_alpha is (mode == 'RGBA')

def test_invalid_and_oversized_images_rejected(tmp_path: Path) -> None:
    empty = tmp_path / 'empty'; empty.touch()
    with pytest.raises(ValueError): validate_image(empty, 'x')
    fake = tmp_path / 'fake.png'; fake.write_text('not an image')
    with pytest.raises(ValueError): validate_image(fake, 'x')
    large = tmp_path / 'large.png'; Image.new('RGB', (20, 20)).save(large)
    with pytest.raises(ValueError, match='IMAGE_TOO_LARGE'): validate_image(large, 'x', 100)
