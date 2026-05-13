import io
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from src.config.settings import settings
from src.model.predictor import DiseasePredictor


def _synthetic_image(width: int = 224, height: int = 224, color: tuple = (180, 90, 40)) -> Image.Image:
    return Image.new("RGB", (width, height), color=color)


def _synthetic_image_bytes(width: int = 224, height: int = 224) -> bytes:
    img = _synthetic_image(width, height)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def predictor_with_mock_model():
    """Return a DiseasePredictor whose internal model is a tiny mock."""
    # Reset singleton for test isolation
    DiseasePredictor._instance = None
    predictor = DiseasePredictor()

    num_classes = settings.NUM_CLASSES
    mock_model = MagicMock()
    # Produce uniform logits → equal probabilities
    logits = torch.zeros(1, num_classes)
    mock_model.return_value = logits
    mock_model.eval = MagicMock(return_value=mock_model)

    predictor._model = mock_model
    return predictor


@pytest.fixture(autouse=True)
def reset_singleton():
    """Ensure singleton is reset between tests."""
    original = DiseasePredictor._instance
    yield
    DiseasePredictor._instance = original


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_predict_returns_valid_disease_label(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    assert result["disease"] in settings.DISEASE_LABELS


def test_predict_confidence_in_range(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_all_scores_sum_to_one(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    scores = list(result["all_scores"].values())
    total = sum(scores)
    assert abs(total - 1.0) < 1e-4, f"Scores sum to {total}, expected ~1.0"


def test_predict_all_scores_has_all_labels(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    assert set(result["all_scores"].keys()) == set(settings.DISEASE_LABELS)


def test_predict_uniform_logits_returns_equal_scores(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    scores = list(result["all_scores"].values())
    expected = 1.0 / settings.NUM_CLASSES
    for score in scores:
        assert abs(score - expected) < 1e-4


def test_predict_bytes(predictor_with_mock_model):
    img_bytes = _synthetic_image_bytes()
    result = predictor_with_mock_model.predict_bytes(img_bytes)
    assert result["disease"] in settings.DISEASE_LABELS
    assert isinstance(result["confidence"], float)


def test_predict_skewed_logits_picks_correct_class():
    """When one logit is much higher, that class should win."""
    DiseasePredictor._instance = None
    predictor = DiseasePredictor()
    num_classes = settings.NUM_CLASSES
    mock_model = MagicMock()

    # Set the 3rd class (index 2 = greening_hlb) very high
    logits = torch.full((1, num_classes), -10.0)
    logits[0, 2] = 10.0
    mock_model.return_value = logits
    mock_model.eval = MagicMock(return_value=mock_model)
    predictor._model = mock_model

    img = _synthetic_image()
    result = predictor.predict(img)
    assert result["disease"] == settings.DISEASE_LABELS[2]
    assert result["confidence"] > 0.99


def test_predict_recommendations_list(predictor_with_mock_model):
    img = _synthetic_image()
    result = predictor_with_mock_model.predict(img)
    assert isinstance(result["recommendations"], list)


def test_predictor_singleton():
    DiseasePredictor._instance = None
    p1 = DiseasePredictor.get_instance()
    p2 = DiseasePredictor.get_instance()
    assert p1 is p2


def test_is_loaded_false_before_load():
    DiseasePredictor._instance = None
    predictor = DiseasePredictor()
    assert predictor.is_loaded is False


def test_is_loaded_true_after_model_assigned(predictor_with_mock_model):
    assert predictor_with_mock_model.is_loaded is True
