import base64
import io
import time
import logging
from typing import List

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import DetectBase64Request, DetectResponse, DiseaseInfo, ModelInfo
from src.config.settings import settings
from src.db.base import get_db
from src.db.models import DiseaseORM
from src.db.repository import DiseaseRepository
from src.model.predictor import DiseasePredictor

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _orm_to_schema(orm: DiseaseORM) -> DiseaseInfo:
    return DiseaseInfo(
        name=orm.name,
        label=orm.label,
        description=orm.description,
        symptoms=orm.symptoms,
        treatment=orm.treatment,
        severity=orm.severity,
    )


def get_predictor() -> DiseasePredictor:
    return DiseasePredictor.get_instance()


@router.post("/detect", response_model=DetectResponse, summary="Detectar doença via upload de imagem")
async def detect_disease(
    file: UploadFile = File(..., description="Imagem da laranja (JPEG, PNG ou WEBP, máx 10 MB)"),
    predictor: DiseasePredictor = Depends(get_predictor),
    db: AsyncSession = Depends(get_db),
) -> DetectResponse:
    """
    Recebe uma imagem via multipart/form-data e retorna a classificação de doença.
    """
    _validate_upload_file(file)
    image_bytes = await file.read()
    _validate_image_size(image_bytes)

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Não foi possível abrir a imagem: {exc}") from exc

    start = time.perf_counter()
    result = predictor.predict(image)
    elapsed_ms = (time.perf_counter() - start) * 1000

    disease_orm = await DiseaseRepository.get_by_label(db, result["disease"])
    recommendations = disease_orm.treatment if disease_orm else []

    return DetectResponse(
        filename=file.filename,
        disease=result["disease"],
        confidence=result["confidence"],
        all_scores=result["all_scores"],
        is_healthy=result["disease"] == "healthy",
        processing_time_ms=round(elapsed_ms, 2),
        recommendations=recommendations,
    )


@router.post("/detect/base64", response_model=DetectResponse, summary="Detectar doença via imagem em base64")
async def detect_disease_base64(
    body: DetectBase64Request,
    predictor: DiseasePredictor = Depends(get_predictor),
    db: AsyncSession = Depends(get_db),
) -> DetectResponse:
    """
    Recebe uma imagem codificada em base64 e retorna a classificação de doença.
    """
    image_bytes = base64.b64decode(body.image_base64)
    _validate_image_size(image_bytes)

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Não foi possível decodificar a imagem: {exc}") from exc

    start = time.perf_counter()
    result = predictor.predict(image)
    elapsed_ms = (time.perf_counter() - start) * 1000

    disease_orm = await DiseaseRepository.get_by_label(db, result["disease"])
    recommendations = disease_orm.treatment if disease_orm else []

    return DetectResponse(
        disease=result["disease"],
        confidence=result["confidence"],
        all_scores=result["all_scores"],
        is_healthy=result["disease"] == "healthy",
        processing_time_ms=round(elapsed_ms, 2),
        recommendations=recommendations,
    )


@router.get("/model/info", response_model=ModelInfo, summary="Informações do modelo atual")
async def get_model_info() -> ModelInfo:
    return ModelInfo(
        model_name=settings.MODEL_NAME,
        model_version=settings.MODEL_VERSION,
        base_architecture=settings.BASE_MODEL,
        num_classes=settings.NUM_CLASSES,
        disease_labels=settings.DISEASE_LABELS,
        serving_endpoint=settings.SERVING_ENDPOINT_NAME,
    )


@router.get("/diseases", response_model=List[DiseaseInfo], summary="Listar doenças detectáveis")
async def list_diseases(db: AsyncSession = Depends(get_db)) -> List[DiseaseInfo]:
    diseases = await DiseaseRepository.get_all(db)
    return [_orm_to_schema(d) for d in diseases]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_upload_file(file: UploadFile) -> None:
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Tipo de arquivo não suportado: '{content_type}'. Use JPEG, PNG ou WEBP.",
        )
    if file.filename:
        ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Extensão de arquivo não suportada: '{ext}'. Use .jpg, .jpeg, .png ou .webp.",
            )


def _validate_image_size(image_bytes: bytes) -> None:
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_IMAGE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Imagem muito grande ({size_mb:.1f} MB). Tamanho máximo: {settings.MAX_IMAGE_SIZE_MB} MB.",
        )
