from typing import List
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Databricks
    DATABRICKS_HOST: str = ""
    DATABRICKS_TOKEN: str = ""
    DATABRICKS_CLUSTER_ID: str = ""

    # MLflow
    MLFLOW_TRACKING_URI: str = "databricks"
    MLFLOW_EXPERIMENT_NAME: str = "/Users/admin/orange-disease-detector"

    # Model
    MODEL_NAME: str = "orange_disease_detector_model"
    MODEL_VERSION: str = "1"
    SERVING_ENDPOINT_NAME: str = "orange-disease-detector-endpoint"
    BASE_MODEL: str = "efficientnet_b3"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8001
    LOG_LEVEL: str = "INFO"

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./orange_disease.db"

    # Image processing
    IMAGE_SIZE: int = 224
    MAX_IMAGE_SIZE_MB: int = 10

    # Disease classification
    NUM_CLASSES: int = 6
    DISEASE_LABELS: List[str] = [
        "healthy",
        "citrus_canker",
        "greening_hlb",
        "brown_spot",
        "melanose",
        "phytophthora_gummosis",
    ]

    @field_validator("MAX_IMAGE_SIZE_MB")
    @classmethod
    def validate_max_image_size(cls, v: int) -> int:
        if v <= 0 or v > 50:
            raise ValueError("MAX_IMAGE_SIZE_MB must be between 1 and 50")
        return v

    @field_validator("IMAGE_SIZE")
    @classmethod
    def validate_image_size(cls, v: int) -> int:
        if v not in (224, 256, 299, 384):
            raise ValueError("IMAGE_SIZE must be one of: 224, 256, 299, 384")
        return v

    @property
    def max_image_bytes(self) -> int:
        return self.MAX_IMAGE_SIZE_MB * 1024 * 1024


settings = Settings()
