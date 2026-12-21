"""Database engine, session factory and the FastAPI session dependency."""

from collections.abc import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


def build_engine(url: URL, connect_timeout: int = 5) -> Engine:
    return create_engine(
        url,
        pool_pre_ping=True,  # transparently replace connections the server dropped
        connect_args={"connect_timeout": connect_timeout},
    )


_settings = get_settings()
# Creating the engine does not connect; the first query does.
engine = build_engine(_settings.database_url(), _settings.db_connect_timeout_seconds)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed afterwards.

    Services decide when to commit; anything left uncommitted is rolled back on close.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
