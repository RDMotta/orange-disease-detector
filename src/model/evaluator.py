import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    accuracy: float
    f1_weighted: float
    f1_per_class: Dict[str, float]
    precision_per_class: Dict[str, float]
    recall_per_class: Dict[str, float]
    confusion_matrix: List[List[int]]
    num_samples: int
    class_labels: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "f1_weighted": self.f1_weighted,
            "f1_per_class": self.f1_per_class,
            "precision_per_class": self.precision_per_class,
            "recall_per_class": self.recall_per_class,
            "confusion_matrix": self.confusion_matrix,
            "num_samples": self.num_samples,
        }

    def __str__(self) -> str:
        lines = [
            f"Accuracy:    {self.accuracy:.4f}",
            f"F1 (weighted): {self.f1_weighted:.4f}",
            f"Num samples: {self.num_samples}",
            "",
            "Per-class metrics:",
        ]
        for label in self.class_labels:
            lines.append(
                f"  {label:30s}  F1={self.f1_per_class.get(label, 0):.4f}  "
                f"P={self.precision_per_class.get(label, 0):.4f}  "
                f"R={self.recall_per_class.get(label, 0):.4f}"
            )
        return "\n".join(lines)


class ModelEvaluator:
    """Evaluates a trained PyTorch model and logs results to MLflow."""

    def __init__(
        self,
        model: nn.Module,
        class_labels: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.class_labels = class_labels or settings.DISEASE_LABELS
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate(
        self,
        test_loader: DataLoader,
        mlflow_run_id: Optional[str] = None,
        log_to_mlflow: bool = True,
    ) -> EvaluationReport:
        """Run evaluation on ``test_loader`` and return an :class:`EvaluationReport`."""
        self.model.eval()
        all_preds: List[int] = []
        all_labels: List[int] = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device, non_blocking=True)
                logits = self.model(images)
                preds = logits.argmax(dim=1).cpu().numpy().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy().tolist())

        num_classes = len(self.class_labels)
        labels_range = list(range(num_classes))

        accuracy = float(accuracy_score(all_labels, all_preds))
        f1_weighted = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
        f1_per_label = f1_score(all_labels, all_preds, average=None, labels=labels_range, zero_division=0)
        precision_per_label = precision_score(all_labels, all_preds, average=None, labels=labels_range, zero_division=0)
        recall_per_label = recall_score(all_labels, all_preds, average=None, labels=labels_range, zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=labels_range).tolist()

        f1_per_class = {self.class_labels[i]: float(f1_per_label[i]) for i in range(len(f1_per_label))}
        precision_per_class = {self.class_labels[i]: float(precision_per_label[i]) for i in range(len(precision_per_label))}
        recall_per_class = {self.class_labels[i]: float(recall_per_label[i]) for i in range(len(recall_per_label))}

        report = EvaluationReport(
            accuracy=accuracy,
            f1_weighted=f1_weighted,
            f1_per_class=f1_per_class,
            precision_per_class=precision_per_class,
            recall_per_class=recall_per_class,
            confusion_matrix=cm,
            num_samples=len(all_labels),
            class_labels=self.class_labels,
        )

        logger.info("Evaluation complete:\n%s", report)

        if log_to_mlflow:
            self._log_to_mlflow(report, mlflow_run_id)

        return report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _log_to_mlflow(self, report: EvaluationReport, run_id: Optional[str] = None) -> None:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

        ctx = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run()
        with ctx:
            mlflow.log_metric("test_accuracy", report.accuracy)
            mlflow.log_metric("test_f1_weighted", report.f1_weighted)
            mlflow.log_metric("test_num_samples", report.num_samples)

            for label, f1 in report.f1_per_class.items():
                mlflow.log_metric(f"test_f1_{label}", f1)
            for label, prec in report.precision_per_class.items():
                mlflow.log_metric(f"test_precision_{label}", prec)
            for label, rec in report.recall_per_class.items():
                mlflow.log_metric(f"test_recall_{label}", rec)

            # Save confusion matrix as an artifact
            import json
            import tempfile
            import os

            with tempfile.TemporaryDirectory() as tmpdir:
                cm_path = os.path.join(tmpdir, "confusion_matrix.json")
                with open(cm_path, "w") as f:
                    json.dump(
                        {
                            "labels": self.class_labels,
                            "matrix": report.confusion_matrix,
                        },
                        f,
                        indent=2,
                    )
                mlflow.log_artifact(cm_path, artifact_path="evaluation")

        logger.info("Evaluation metrics logged to MLflow.")
