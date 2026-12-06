"""Async SQLAlchemy engine and session management.

The database is optional. When ``DATABASE_URL`` is unset the application uses
an in-memory evaluation repository, so local development needs no database.
Docker Compose sets a PostgreSQL URL and runs Alembic before the API starts.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Database:
    """Owns one async engine and session factory for the process."""

    def __init__(self, settings: Settings) -> None:
        self._url = settings.database_url
        self._echo = settings.database_echo
        self._auto_create = settings.database_auto_create
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        self._started = False

    @property
    def enabled(self) -> bool:
        return bool(self._url)

    @property
    def backend(self) -> str:
        if not self._url:
            return "memory"
        if self._url.startswith("sqlite"):
            return "sqlite"
        if self._url.startswith("postgresql"):
            return "postgresql"
        return "unknown"

    @property
    def engine(self) -> AsyncEngine | None:
        return self._engine

    async def init(self, *, create_all: bool | None = None) -> None:
        if not self._url or self._engine is not None:
            return
        kwargs: dict[str, object] = {"echo": self._echo, "future": True}
        if self._url.startswith("sqlite") and ":memory:" in self._url:
            kwargs["poolclass"] = StaticPool
            kwargs["connect_args"] = {"check_same_thread": False}
        self._engine = create_async_engine(self._url, **kwargs)
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False, class_=AsyncSession
        )
        should_create = self._auto_create if create_all is None else create_all
        if should_create:
            from app.persistence.models import Base

            async with self._engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
            logger.info("database_tables_created", extra={"backend": self.backend})
        self._started = True
        logger.info("database_ready", extra={"backend": self.backend})

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        if self._session_factory is None:
            raise RuntimeError("Database is not initialized.")
        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def health(self) -> tuple[bool, str]:
        if not self._url:
            return False, "DATABASE_URL is not set; using in-memory evaluation history"
        if self._engine is None:
            return False, "database engine is not initialized"
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except Exception as exc:
            logger.warning("database_health_failed", extra={"error": type(exc).__name__})
            return False, f"database unreachable ({type(exc).__name__})"
        return True, f"{self.backend} connection ok"

    async def aclose(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            self._started = False
