import io
import logging
from typing import Union

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.config.settings import settings

logger = logging.getLogger(__name__)

# ImageNet statistics used for normalisation
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}


class ImagePreprocessor:
    """Handles image preprocessing for training and inference.

    Parameters
    ----------
    image_size:
        Target spatial dimension (square crop). Default: 224.
    """

    def __init__(self, image_size: int = settings.IMAGE_SIZE) -> None:
        self.image_size = image_size

    # ------------------------------------------------------------------
    # Transform builders
    # ------------------------------------------------------------------

    def preprocess_for_training(self) -> transforms.Compose:
        """Returns a torchvision transform pipeline with data augmentation."""
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.image_size,
                    scale=(0.7, 1.0),
                    ratio=(0.75, 1.333),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=30),
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.05,
                ),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

    def preprocess_for_inference(self) -> transforms.Compose:
        """Returns a deterministic transform pipeline for inference."""
        return transforms.Compose(
            [
                transforms.Resize(
                    int(self.image_size * 1.143),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

    # ------------------------------------------------------------------
    # Direct preprocessing methods
    # ------------------------------------------------------------------

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a PIL Image for inference, returning a 4-D batch tensor."""
        self.validate_image(image)
        transform = self.preprocess_for_inference()
        tensor = transform(image.convert("RGB"))
        return tensor.unsqueeze(0)  # shape: (1, 3, H, W)

    def preprocess_bytes(self, image_bytes: bytes) -> torch.Tensor:
        """Decode raw bytes into a preprocessed tensor ready for inference."""
        if len(image_bytes) > settings.max_image_bytes:
            size_mb = len(image_bytes) / (1024 * 1024)
            raise ValueError(
                f"Imagem muito grande ({size_mb:.1f} MB). "
                f"Máximo: {settings.MAX_IMAGE_SIZE_MB} MB."
            )
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except UnidentifiedImageError as exc:
            raise ValueError("Bytes fornecidos não correspondem a uma imagem válida.") from exc
        return self.preprocess_image(image)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_image(image: Union[Image.Image, bytes]) -> None:
        """Raise ValueError for unsupported formats or extremely small images."""
        if isinstance(image, bytes):
            try:
                image = Image.open(io.BytesIO(image))
            except UnidentifiedImageError as exc:
                raise ValueError("Dados de imagem inválidos.") from exc

        fmt = (image.format or "").upper()
        if fmt and fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Formato '{fmt}' não suportado. Use: {', '.join(sorted(SUPPORTED_FORMATS))}."
            )

        w, h = image.size
        if w < 32 or h < 32:
            raise ValueError(f"Imagem muito pequena ({w}×{h}). Dimensão mínima: 32×32 pixels.")
