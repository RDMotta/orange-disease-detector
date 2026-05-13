"""SQLAlchemy ORM models for the orange disease detector."""
from __future__ import annotations

from sqlalchemy import JSON, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base


class DiseaseORM(Base):
    """Represents a detectable orange disease in the database."""

    __tablename__ = "diseases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    label: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(String(1024), nullable=False)
    symptoms: Mapped[list] = mapped_column(JSON, nullable=False)   # List[str]
    treatment: Mapped[list] = mapped_column(JSON, nullable=False)  # List[str]
    severity: Mapped[str] = mapped_column(String(16), nullable=False)

    def __repr__(self) -> str:
        return f"<DiseaseORM label={self.label!r} name={self.name!r}>"
