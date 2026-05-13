"""Database migration and seed functions.

Called once on application startup to:
  1. Create all tables (idempotent via CREATE TABLE IF NOT EXISTS).
  2. Seed the diseases table with the initial catalog if empty.
"""
from __future__ import annotations

import logging

from sqlalchemy import func, select

from src.db.base import AsyncSessionLocal, engine, Base
from src.db.models import DiseaseORM

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Initial seed data
# ---------------------------------------------------------------------------
_SEED_DISEASES: list[dict] = [
    {
        "label": "healthy",
        "name": "Saudável",
        "description": "Fruto de laranja sem sinais de doença.",
        "symptoms": [
            "Cor uniforme e vibrante",
            "Casca lisa sem lesões",
            "Ausência de manchas ou deformações",
        ],
        "treatment": [
            "Manter práticas preventivas",
            "Adubação equilibrada",
            "Irrigação adequada",
        ],
        "severity": "none",
    },
    {
        "label": "citrus_canker",
        "name": "Cancro Cítrico",
        "description": "Doença bacteriana causada por Xanthomonas citri subsp. citri.",
        "symptoms": [
            "Lesões circulares com halo amarelo nas folhas e frutos",
            "Manchas elevadas e ásperas na casca",
            "Queda prematura de frutos",
        ],
        "treatment": [
            "Aplicação de bactericidas à base de cobre",
            "Eliminação e queima de material infectado",
            "Quarentena rigorosa — doença de notificação obrigatória",
            "Nunca mover material vegetal entre áreas",
        ],
        "severity": "high",
    },
    {
        "label": "greening_hlb",
        "name": "Greening (HLB — Huanglongbing)",
        "description": (
            "Doença causada pela bactéria Candidatus Liberibacter, "
            "transmitida pelo psilídeo Diaphorina citri."
        ),
        "symptoms": [
            "Amarelecimento assimétrico das folhas (mottling)",
            "Frutos pequenos, deformados e com baixo teor de suco",
            "Sementes abortadas",
            "Ramos com folhas menores e cloróticas",
        ],
        "treatment": [
            "Erradicação imediata de plantas infectadas",
            "Controle químico e biológico do vetor psilídeo",
            "Uso exclusivo de mudas certificadas",
            "Monitoramento contínuo do pomar",
        ],
        "severity": "critical",
    },
    {
        "label": "brown_spot",
        "name": "Mancha Marrom (Alternária)",
        "description": "Doença fúngica causada por Alternaria alternata f. sp. citri.",
        "symptoms": [
            "Manchas marrons circulares com halo amarelo",
            "Necroses nas folhas jovens",
            "Lesões superficiais escuras na casca dos frutos",
        ],
        "treatment": [
            "Aplicação de fungicidas preventivos (trifloxistrobina, azoxistrobina)",
            "Remoção de folhas e frutos infectados",
            "Evitar umidade excessiva no dossel",
        ],
        "severity": "medium",
    },
    {
        "label": "melanose",
        "name": "Melanose",
        "description": (
            "Doença fúngica causada por Diaporthe citri, "
            "favorecida pela presença de madeira morta."
        ),
        "symptoms": [
            "Pontuações escuras e ásperas na casca",
            "Superfície rugosa ('lagarta' ou 'lágrima de areia')",
            "Frutos com valor comercial reduzido",
        ],
        "treatment": [
            "Remoção e destruição de galhos secos",
            "Aplicação de fungicidas cúpricos nas primeiras horas após chuva",
            "Podas sanitárias regulares",
        ],
        "severity": "low",
    },
    {
        "label": "phytophthora_gummosis",
        "name": "Gomose de Phytophthora",
        "description": (
            "Doença causada por Phytophthora parasitica e P. citrophthora, "
            "que afeta o colo e raízes."
        ),
        "symptoms": [
            "Exsudação de goma no tronco e galhos",
            "Lesões encharcadas e escurecidas no colo",
            "Declínio progressivo da planta e amarelecimento das folhas",
        ],
        "treatment": [
            "Melhoria da drenagem do solo",
            "Aplicação de metalaxil ou fosetil-alumínio",
            "Evitar ferimentos no tronco",
            "Enxertia em porta-enxertos resistentes",
        ],
        "severity": "high",
    },
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run_migrations() -> None:
    """Create tables (if not exist) and seed initial data."""
    await _create_tables()
    await _seed_diseases()


async def _create_tables() -> None:
    """Run CREATE TABLE IF NOT EXISTS for all models."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables verified/created.")


async def _seed_diseases() -> None:
    """Insert seed diseases only if the table is empty (idempotent)."""
    async with AsyncSessionLocal() as session:
        count_result = await session.execute(select(func.count()).select_from(DiseaseORM))
        count = count_result.scalar_one()
        if count > 0:
            logger.info("Diseases table already has %d records; skipping seed.", count)
            return

        logger.info("Seeding %d diseases into the database…", len(_SEED_DISEASES))
        for data in _SEED_DISEASES:
            session.add(DiseaseORM(**data))
        await session.commit()
        logger.info("Disease seed completed.")
