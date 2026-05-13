"""Repository layer for DiseaseORM — abstracts all database queries."""
from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import DiseaseORM


class DiseaseRepository:
    """All database operations for the diseases table."""

    @staticmethod
    async def get_all(session: AsyncSession) -> Sequence[DiseaseORM]:
        """Return all diseases ordered by id."""
        result = await session.execute(select(DiseaseORM).order_by(DiseaseORM.id))
        return result.scalars().all()

    @staticmethod
    async def get_by_label(session: AsyncSession, label: str) -> Optional[DiseaseORM]:
        """Return a single disease by its label, or None if not found."""
        result = await session.execute(
            select(DiseaseORM).where(DiseaseORM.label == label)
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def upsert(session: AsyncSession, data: dict) -> DiseaseORM:
        """Insert or update a disease record by label."""
        existing = await DiseaseRepository.get_by_label(session, data["label"])
        if existing is None:
            orm = DiseaseORM(**data)
            session.add(orm)
        else:
            for key, value in data.items():
                setattr(existing, key, value)
            orm = existing
        await session.commit()
        await session.refresh(orm)
        return orm
