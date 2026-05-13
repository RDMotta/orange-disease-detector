import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.config.settings import settings

logger = logging.getLogger(__name__)


class CitrusImageDataset(Dataset):
    """PyTorch Dataset for citrus disease images.

    Expected directory structure (one sub-directory per class)::

        root/
            healthy/
                img001.jpg
                img002.jpg
            citrus_canker/
                img001.jpg
            ...
    """

    def __init__(
        self,
        image_paths: List[Path],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


class ImageDataLoader:
    """Loads citrus disease images from a directory and creates train/val/test splits."""

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        batch_size: int = 32,
        num_workers: int = 4,
        seed: int = 42,
    ) -> None:
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self._all_paths: List[Path] = []
        self._all_labels: List[int] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_from_directory(self, path: str | Path) -> None:
        """Scan ``path`` for class sub-directories and populate internal index."""
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")

        class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
        if not class_dirs:
            raise ValueError(f"No class subdirectories found in: {root}")

        # Build class ↔ index mapping (use settings labels order when available)
        ordered_labels = settings.DISEASE_LABELS
        self.class_to_idx = {}
        for d in class_dirs:
            if d.name in ordered_labels:
                self.class_to_idx[d.name] = ordered_labels.index(d.name)
            else:
                idx = len(self.class_to_idx)
                self.class_to_idx[d.name] = idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        self._all_paths = []
        self._all_labels = []
        for class_dir in class_dirs:
            if class_dir.name not in self.class_to_idx:
                continue
            label = self.class_to_idx[class_dir.name]
            for file_path in class_dir.iterdir():
                if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    self._all_paths.append(file_path)
                    self._all_labels.append(label)

        logger.info(
            "Loaded %d images across %d classes from %s",
            len(self._all_paths),
            len(self.class_to_idx),
            root,
        )

    def get_data_loaders(
        self,
        train_transform: Optional[transforms.Compose] = None,
        val_transform: Optional[transforms.Compose] = None,
    ) -> Dict[str, DataLoader]:
        """Split data and return {'train': ..., 'val': ..., 'test': ...} DataLoaders."""
        if not self._all_paths:
            raise RuntimeError("Call load_from_directory() before get_data_loaders()")

        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(self._all_paths)).tolist()

        n = len(indices)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]

        from src.data.preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor(image_size=settings.IMAGE_SIZE)
        _train_tf = train_transform or preprocessor.preprocess_for_training()
        _val_tf = val_transform or preprocessor.preprocess_for_inference()

        train_ds = CitrusImageDataset(
            [self._all_paths[i] for i in train_idx],
            [self._all_labels[i] for i in train_idx],
            transform=_train_tf,
        )
        val_ds = CitrusImageDataset(
            [self._all_paths[i] for i in val_idx],
            [self._all_labels[i] for i in val_idx],
            transform=_val_tf,
        )
        test_ds = CitrusImageDataset(
            [self._all_paths[i] for i in test_idx],
            [self._all_labels[i] for i in test_idx],
            transform=_val_tf,
        )

        train_sampler = self._get_weighted_sampler(train_ds.labels)

        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            sampler=train_sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        logger.info(
            "DataLoaders created — train: %d, val: %d, test: %d",
            len(train_ds),
            len(val_ds),
            len(test_ds),
        )
        return {"train": train_loader, "val": val_loader, "test": test_loader}

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for weighted loss."""
        if not self._all_labels:
            raise RuntimeError("Call load_from_directory() first")
        counts = np.bincount(self._all_labels, minlength=len(self.class_to_idx)).astype(float)
        counts = np.where(counts == 0, 1, counts)
        weights = 1.0 / counts
        weights /= weights.sum()
        return torch.tensor(weights, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_weighted_sampler(self, labels: List[int]) -> WeightedRandomSampler:
        counts = np.bincount(labels, minlength=len(self.class_to_idx)).astype(float)
        counts = np.where(counts == 0, 1, counts)
        class_weights = 1.0 / counts
        sample_weights = [class_weights[label] for label in labels]
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
