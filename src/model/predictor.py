import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from PIL import Image

from src.config.settings import settings
from src.data.preprocessor import ImagePreprocessor

logger = logging.getLogger(__name__)


class DiseasePredictor:
    """Loads a trained model and performs disease inference on PIL images.

    Implements a thread-safe singleton so the model is loaded once per process.
    """

    _instance: Optional["DiseasePredictor"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        self._model: Optional[nn.Module] = None
        self._preprocessor = ImagePreprocessor(image_size=settings.IMAGE_SIZE)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._labels: List[str] = settings.DISEASE_LABELS

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls) -> "DiseasePredictor":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(
        self,
        model_uri: Optional[str] = None,
        local_path: Optional[str] = None,
    ) -> None:
        """Load the model from MLflow or a local checkpoint.

        Priority: ``model_uri`` > ``local_path`` > MLflow registered model.
        """
        if model_uri:
            self._load_from_mlflow_uri(model_uri)
        elif local_path:
            self._load_from_local_path(local_path)
        else:
            self._load_from_mlflow_registry()

    def _load_from_mlflow_uri(self, model_uri: str) -> None:
        import mlflow.pytorch

        logger.info("Loading model from MLflow URI: %s", model_uri)
        self._model = mlflow.pytorch.load_model(model_uri, map_location=self._device)
        self._model.eval()

    def _load_from_local_path(self, local_path: str) -> None:
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        logger.info("Loading model from local path: %s", path)
        self._model = self._build_base_model()
        state = torch.load(path, map_location=self._device)
        self._model.load_state_dict(state)
        self._model.eval()

    def _load_from_mlflow_registry(self) -> None:
        try:
            import mlflow
            import mlflow.pytorch

            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            model_uri = f"models:/{settings.MODEL_NAME}/{settings.MODEL_VERSION}"
            logger.info("Loading registered model from MLflow: %s", model_uri)
            self._model = mlflow.pytorch.load_model(model_uri, map_location=self._device)
            self._model.eval()
            logger.info("Model loaded from MLflow registry successfully.")
        except Exception as exc:
            logger.warning(
                "Could not load model from MLflow registry (%s). "
                "Falling back to untrained base model for inference.",
                exc,
            )
            self._model = self._build_base_model()
            self._model.eval()

    def _build_base_model(self) -> nn.Module:
        try:
            import timm

            model = timm.create_model(
                settings.BASE_MODEL,
                pretrained=False,
                num_classes=settings.NUM_CLASSES,
            )
            return model.to(self._device)
        except Exception as exc:
            raise RuntimeError(f"Failed to build base model '{settings.BASE_MODEL}': {exc}") from exc

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """Classify a PIL image and return disease label + scores.

        Returns
        -------
        dict with keys:
            - ``disease``: predicted class label (str)
            - ``confidence``: probability of predicted class (float)
            - ``all_scores``: {label: probability} for all classes (dict)
        """
        if self._model is None:
            self.load_model()

        tensor = self._preprocessor.preprocess_image(image).to(self._device)
        with torch.no_grad():
            logits = self._model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        predicted_idx = int(torch.tensor(probabilities).argmax().item())
        predicted_label = self._labels[predicted_idx] if predicted_idx < len(self._labels) else "unknown"
        confidence = probabilities[predicted_idx]

        all_scores = {
            label: round(float(probabilities[i]), 6)
            for i, label in enumerate(self._labels)
            if i < len(probabilities)
        }

        return {
            "disease": predicted_label,
            "confidence": round(confidence, 6),
            "all_scores": all_scores,
        }

    def predict_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Classify raw image bytes. Convenience wrapper around :meth:`predict`."""
        import io

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.predict(image)

    def predict_via_endpoint(self, image_bytes: bytes) -> Dict[str, Any]:
        """Call the Databricks Model Serving endpoint instead of the local model."""
        import base64
        import json

        from databricks.sdk import WorkspaceClient

        client = WorkspaceClient(
            host=settings.DATABRICKS_HOST,
            token=settings.DATABRICKS_TOKEN,
        )
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        response = client.serving_endpoints.query(
            name=settings.SERVING_ENDPOINT_NAME,
            inputs=[{"image_base64": encoded}],
        )
        predictions = response.predictions
        if not predictions:
            raise RuntimeError("Empty response from serving endpoint.")
        return predictions[0] if isinstance(predictions[0], dict) else json.loads(predictions[0])
