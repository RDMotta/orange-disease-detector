import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.config.settings import settings

logger = logging.getLogger(__name__)

try:
    import timm
    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False
    logger.warning("timm not installed — model building will fail")


def build_model(base_model: str = settings.BASE_MODEL, num_classes: int = settings.NUM_CLASSES) -> nn.Module:
    """Create and return a fine-tune-ready model from timm."""
    if not _TIMM_AVAILABLE:
        raise ImportError("Install 'timm' to use this function.")
    model = timm.create_model(base_model, pretrained=True, num_classes=num_classes)
    return model


class EarlyStopping:
    """Stop training when validation loss has not improved for ``patience`` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def __call__(self, val_loss: float) -> None:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


class DiseaseDetectorTrainer:
    """Fine-tunes an EfficientNet-B3 (or similar) for orange disease classification."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        base_model: str = settings.BASE_MODEL,
        num_classes: int = settings.NUM_CLASSES,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        num_epochs: int = 30,
        patience: int = 7,
        checkpoint_dir: str = "checkpoints",
        class_weights: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Trainer using device: %s", self.device)

        self.model = (model or build_model(base_model, num_classes)).to(self.device)

        weight_tensor = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler: Optional[CosineAnnealingLR] = None

        self.best_val_accuracy: float = 0.0
        self.best_model_path: Optional[Path] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
    ) -> Dict[str, float]:
        """Run the full training loop and return best metrics."""
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name or settings.MLFLOW_EXPERIMENT_NAME)

        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.num_epochs, eta_min=1e-6)
        early_stopping = EarlyStopping(patience=self.patience)

        with mlflow.start_run(run_name=run_name or "disease_detector_training"):
            mlflow.log_params(
                {
                    "base_model": settings.BASE_MODEL,
                    "num_classes": self.num_classes,
                    "learning_rate": self.learning_rate,
                    "weight_decay": self.weight_decay,
                    "num_epochs": self.num_epochs,
                    "patience": self.patience,
                    "train_batches": len(train_loader),
                    "val_batches": len(val_loader),
                }
            )

            for epoch in range(1, self.num_epochs + 1):
                t0 = time.time()
                train_metrics = self._run_epoch(train_loader, training=True)
                val_metrics = self._run_epoch(val_loader, training=False)
                elapsed = time.time() - t0

                mlflow.log_metrics(
                    {
                        "train_loss": train_metrics["loss"],
                        "train_accuracy": train_metrics["accuracy"],
                        "train_f1": train_metrics["f1"],
                        "val_loss": val_metrics["loss"],
                        "val_accuracy": val_metrics["accuracy"],
                        "val_f1": val_metrics["f1"],
                        "epoch_time_s": elapsed,
                    },
                    step=epoch,
                )

                logger.info(
                    "Epoch %d/%d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f | %.1fs",
                    epoch,
                    self.num_epochs,
                    train_metrics["loss"],
                    train_metrics["accuracy"],
                    val_metrics["loss"],
                    val_metrics["accuracy"],
                    elapsed,
                )

                if val_metrics["accuracy"] > self.best_val_accuracy:
                    self.best_val_accuracy = val_metrics["accuracy"]
                    self.best_model_path = self.save_model(f"best_model_epoch{epoch}.pt")
                    logger.info("New best model saved (val_acc=%.4f)", self.best_val_accuracy)

                self.scheduler.step()
                early_stopping(val_metrics["loss"])
                if early_stopping.should_stop:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

            # Log the best model artifact to MLflow
            if self.best_model_path and self.best_model_path.exists():
                self._reload_best_model()
                mlflow.pytorch.log_model(self.model, artifact_path="model")
                mlflow.log_metric("best_val_accuracy", self.best_val_accuracy)

        return {"best_val_accuracy": self.best_val_accuracy}

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the current model on ``val_loader`` without MLflow logging."""
        return self._run_epoch(val_loader, training=False)

    def save_model(self, filename: str = "model.pt") -> Path:
        """Save model state dict to ``self.checkpoint_dir / filename``."""
        path = self.checkpoint_dir / filename
        torch.save(self.model.state_dict(), path)
        logger.info("Model checkpoint saved to %s", path)
        return path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, training: bool) -> Dict[str, float]:
        self.model.train(training)
        total_loss = 0.0
        all_preds: list = []
        all_labels: list = []

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                if training:
                    self.optimizer.zero_grad()

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                if training:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * images.size(0)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        n = len(all_labels)
        avg_loss = total_loss / n if n > 0 else 0.0
        accuracy = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))

        return {"loss": avg_loss, "accuracy": accuracy, "f1": f1}

    def _reload_best_model(self) -> None:
        if self.best_model_path and self.best_model_path.exists():
            self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))
            logger.info("Best model weights reloaded from %s", self.best_model_path)
