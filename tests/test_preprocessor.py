import io

import numpy as np
import pytest
import torch
from PIL import Image

from src.config.settings import settings
from src.data.preprocessor import ImagePreprocessor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_image(width: int = 400, height: int = 300, color: tuple = (200, 120, 60)) -> Image.Image:
    return Image.new("RGB", (width, height), color=color)


def make_image_bytes(width: int = 400, height: int = 300, fmt: str = "JPEG") -> bytes:
    img = make_image(width, height)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def preprocessor() -> ImagePreprocessor:
    return ImagePreprocessor(image_size=224)


# ---------------------------------------------------------------------------
# Tests: preprocess_for_inference
# ---------------------------------------------------------------------------


def test_inference_transform_output_shape(preprocessor):
    img = make_image(400, 300)
    transform = preprocessor.preprocess_for_inference()
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224), f"Expected (3,224,224), got {tensor.shape}"


def test_inference_transform_output_type(preprocessor):
    img = make_image()
    transform = preprocessor.preprocess_for_inference()
    tensor = transform(img)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.dtype == torch.float32


def test_inference_transform_is_normalized(preprocessor):
    """After normalization with ImageNet stats, values should leave [0,1] range."""
    img = make_image(224, 224, color=(255, 255, 255))
    transform = preprocessor.preprocess_for_inference()
    tensor = transform(img)
    # At least some values should be outside [0, 1] due to normalization
    assert tensor.max().item() > 1.0 or tensor.min().item() < 0.0


# ---------------------------------------------------------------------------
# Tests: preprocess_for_training
# ---------------------------------------------------------------------------


def test_training_transform_output_shape(preprocessor):
    img = make_image(400, 400)
    transform = preprocessor.preprocess_for_training()
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224)


def test_training_transform_is_tensor(preprocessor):
    img = make_image()
    transform = preprocessor.preprocess_for_training()
    tensor = transform(img)
    assert isinstance(tensor, torch.Tensor)


def test_training_augmentation_produces_different_results(preprocessor):
    """Repeated training transforms on the same image should differ (stochastic augmentation)."""
    img = make_image(300, 300)
    transform = preprocessor.preprocess_for_training()
    results = [transform(img) for _ in range(5)]
    # Not all tensors should be identical (very unlikely with flips/rotations)
    are_all_equal = all(torch.allclose(results[0], r) for r in results[1:])
    assert not are_all_equal, "All augmented tensors are identical — augmentation may not be working"


# ---------------------------------------------------------------------------
# Tests: preprocess_image (batch tensor)
# ---------------------------------------------------------------------------


def test_preprocess_image_batch_shape(preprocessor):
    img = make_image()
    tensor = preprocessor.preprocess_image(img)
    assert tensor.shape == (1, 3, 224, 224), f"Expected (1,3,224,224), got {tensor.shape}"


def test_preprocess_image_rgba_converted(preprocessor):
    """RGBA images should be automatically converted to RGB."""
    img = Image.new("RGBA", (300, 300), color=(100, 150, 200, 128))
    tensor = preprocessor.preprocess_image(img)
    assert tensor.shape == (1, 3, 224, 224)


# ---------------------------------------------------------------------------
# Tests: preprocess_bytes
# ---------------------------------------------------------------------------


def test_preprocess_bytes_jpeg(preprocessor):
    jpeg_bytes = make_image_bytes(fmt="JPEG")
    tensor = preprocessor.preprocess_bytes(jpeg_bytes)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_bytes_png(preprocessor):
    png_bytes = make_image_bytes(fmt="PNG")
    tensor = preprocessor.preprocess_bytes(png_bytes)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_bytes_invalid_data(preprocessor):
    with pytest.raises(ValueError, match="imagem válida"):
        preprocessor.preprocess_bytes(b"not an image at all")


def test_preprocess_bytes_too_large(preprocessor):
    # Create bytes that exceed the limit
    big_bytes = b"x" * (settings.MAX_IMAGE_SIZE_MB * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="[Gg]rande|grande|MB"):
        preprocessor.preprocess_bytes(big_bytes)


# ---------------------------------------------------------------------------
# Tests: validate_image
# ---------------------------------------------------------------------------


def test_validate_image_valid(preprocessor):
    img = make_image(300, 300)
    # Should not raise
    ImagePreprocessor.validate_image(img)


def test_validate_image_too_small(preprocessor):
    tiny = Image.new("RGB", (20, 20), color=(0, 0, 0))
    with pytest.raises(ValueError, match="[Pp]equena|pequena|32"):
        ImagePreprocessor.validate_image(tiny)


def test_validate_image_bytes_invalid(preprocessor):
    with pytest.raises(ValueError, match="[Ii]nválido|inválido|inválida"):
        ImagePreprocessor.validate_image(b"garbage")


# ---------------------------------------------------------------------------
# Tests: custom image_size
# ---------------------------------------------------------------------------


def test_custom_image_size():
    preprocessor_256 = ImagePreprocessor(image_size=256)
    img = make_image(500, 500)
    transform = preprocessor_256.preprocess_for_inference()
    tensor = transform(img)
    assert tensor.shape == (3, 256, 256)
