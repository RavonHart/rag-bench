"""
SQLAlchemy engine and session setup for the SQLite database.

This file owns the DB connection itself — nothing about Project/Document/
Experiment shape lives here, just the plumbing to get a session.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.core.config import settings

# SQLite-specific: check_same_thread=False is required because FastAPI can
# handle requests on different threads (e.g. via asyncio.to_thread), and
# SQLite's default driver disallows sharing a connection across threads.
# Safe here because we open a new session per request rather than sharing
# one connection across threads simultaneously.
engine = create_engine(
    f"sqlite:///{settings.sqlite_db_path}",
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

# Base class every SQLAlchemy table model inherits from.
Base = declarative_base()


def init_db() -> None:
    """Create all tables if they don't exist yet. Call once at app startup."""
    Base.metadata.create_all(bind=engine)


def get_session():
    """
    FastAPI dependency — yields a session and guarantees it's closed after
    the request, even if an exception is raised.
    """
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()