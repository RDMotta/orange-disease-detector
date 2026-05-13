import base64
import io
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from PIL import Image

from src.api.app import app


def _make_jpeg_bytes(width: int = 224, height: int = 224, color: tuple = (200, 100, 50)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


_FAKE_PREDICTION: Dict[str, Any] = {
    "disease": "healthy",
    "confidence": 0.95,
    "all_scores": {
        "healthy": 0.95,
        "citrus_canker": 0.01,
        "greening_hlb": 0.01,
        "brown_spot": 0.01,
        "melanose": 0.01,
        "phytophthora_gummosis": 0.01,
    },
    "recommendations": ["Manter adubação equilibrada."],
}


@pytest.fixture
def mock_predictor():
    predictor = MagicMock()
    predictor.is_loaded = True
    predictor.predict.return_value = _FAKE_PREDICTION
    predictor.load_model.return_value = None
    return predictor


@pytest.fixture
def client(mock_predictor):
    """Async test client with mocked predictor and lifespan bypassed."""
    with patch("src.model.predictor.DiseasePredictor.get_instance", return_value=mock_predictor):
        with patch("src.api.app.DiseasePredictor.get_instance", return_value=mock_predictor):
            with patch("src.api.routes.get_predictor", return_value=mock_predictor):
                import httpx
                transport = ASGITransport(app=app)
                return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_health_check(client):
    async with client as c:
        response = await c.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


@pytest.mark.asyncio
async def test_detect_valid_jpeg(client, mock_predictor):
    jpeg_bytes = _make_jpeg_bytes()
    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect",
                files={"file": ("orange.jpg", jpeg_bytes, "image/jpeg")},
            )
    assert response.status_code == 200
    body = response.json()
    assert body["disease"] == "healthy"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["is_healthy"] is True
    assert "processing_time_ms" in body
    assert isinstance(body["recommendations"], list)


@pytest.mark.asyncio
async def test_detect_valid_png(client, mock_predictor):
    img = Image.new("RGB", (224, 224), color=(0, 200, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect",
                files={"file": ("orange.png", png_bytes, "image/png")},
            )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_detect_invalid_file_type(client, mock_predictor):
    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect",
                files={"file": ("document.pdf", b"%PDF-1.4", "application/pdf")},
            )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_detect_base64(client, mock_predictor):
    jpeg_bytes = _make_jpeg_bytes()
    img_b64 = base64.b64encode(jpeg_bytes).decode("utf-8")

    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect/base64",
                json={"image_base64": img_b64},
            )
    assert response.status_code == 200
    body = response.json()
    assert body["disease"] == "healthy"


@pytest.mark.asyncio
async def test_detect_base64_invalid(client, mock_predictor):
    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect/base64",
                json={"image_base64": "NOT_VALID_BASE64!!!"},
            )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_diseases(client):
    async with client as c:
        response = await c.get("/diseases")
    assert response.status_code == 200
    diseases = response.json()
    assert isinstance(diseases, list)
    assert len(diseases) == 6
    labels = [d["label"] for d in diseases]
    assert "healthy" in labels
    assert "citrus_canker" in labels
    assert "greening_hlb" in labels


@pytest.mark.asyncio
async def test_model_info(client):
    async with client as c:
        response = await c.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert "model_name" in body
    assert "disease_labels" in body
    assert body["num_classes"] == 6


@pytest.mark.asyncio
async def test_detect_disease_scores_present(client, mock_predictor):
    mock_predictor.predict.return_value = {
        "disease": "citrus_canker",
        "confidence": 0.88,
        "all_scores": {
            "healthy": 0.02,
            "citrus_canker": 0.88,
            "greening_hlb": 0.02,
            "brown_spot": 0.03,
            "melanose": 0.03,
            "phytophthora_gummosis": 0.02,
        },
        "recommendations": ["Isolar a área afetada."],
    }
    jpeg_bytes = _make_jpeg_bytes()
    async with client as c:
        with patch("src.api.routes.get_predictor", return_value=mock_predictor):
            response = await c.post(
                "/detect",
                files={"file": ("orange.jpg", jpeg_bytes, "image/jpeg")},
            )
    assert response.status_code == 200
    body = response.json()
    assert body["disease"] == "citrus_canker"
    assert body["is_healthy"] is False
    assert len(body["all_scores"]) == 6
