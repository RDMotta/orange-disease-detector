import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.config.settings import settings
from src.db.migrations import run_migrations
from src.model.predictor import DiseasePredictor

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Run DB migrations, load the model on startup; release resources on shutdown."""
    logger.info("Initialising Orange Disease Detector API…")
    await run_migrations()
    logger.info("Database migrations completed.")
    predictor = DiseasePredictor.get_instance()
    predictor.load_model()
    logger.info("Model loaded successfully. API ready.")
    yield
    logger.info("Shutting down Orange Disease Detector API.")


app = FastAPI(
    title="Orange Disease Detector API",
    description=(
        "API de detecção de doenças em laranjas/citros a partir de imagens. "
        "Utiliza EfficientNet-B3 treinado com PyTorch e integrado ao MLflow/Databricks."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS Middleware
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request size validation middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        size = int(content_length)
        max_bytes = settings.max_image_bytes
        if size > max_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "detail": (
                        f"Requisição muito grande ({size / (1024*1024):.1f} MB). "
                        f"Máximo permitido: {settings.MAX_IMAGE_SIZE_MB} MB."
                    )
                },
            )
    return await call_next(request)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
app.include_router(router, tags=["Detection"])


@app.get("/health", tags=["Health"])
async def health_check():
    """Verifica se a API está operacional."""
    predictor = DiseasePredictor.get_instance()
    return {
        "status": "ok",
        "model_loaded": predictor.is_loaded,
        "model_name": settings.MODEL_NAME,
        "model_version": settings.MODEL_VERSION,
    }


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "Erro interno do servidor. Tente novamente em instantes."},
    )
