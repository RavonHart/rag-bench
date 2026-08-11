"""
Domain models for Project and Document.

These are Pydantic models used across services/ and api/ — the "shape of
the data in code." They are NOT the database schema; storage/ has separate
SQLAlchemy models and converts between the two at the persistence boundary.
Keeping them separate means a DB schema change never ripples into business
logic or API contracts.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import DocumentStatus, ProjectStatus


class Document(BaseModel):
    """A single uploaded PDF within a project."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    project_id: str
    filename: str
    file_path: str
    status: DocumentStatus = DocumentStatus.UPLOADED
    error_message: str | None = None   # populated only if status == FAILED
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    page_count: int | None = None      # set after PyMuPDF extraction
    chunk_count: int | None = None     # set after chunking


class Project(BaseModel):
    """
    A project is the top-level container: a document collection plus its
    FAISS index plus its experiment history.

    Note: the FAISS index object itself is never stored on this model —
    it's a large, mutable, in-memory object with its own lifecycle, owned
    by storage/faiss_store.py. This model only tracks metadata ABOUT the
    index (status, total chunk count), keeping this model cheap to
    serialize into API responses.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: ProjectStatus = ProjectStatus.EMPTY
    document_ids: list[str] = Field(default_factory=list)
    total_chunk_count: int = 0


class ProjectCreateRequest(BaseModel):
    """Request body for POST /projects — deliberately separate from Project
    so callers can't set fields like `id` or `status` on creation."""

    name: str
    description: str | None = None


class ProjectResponse(BaseModel):
    """
    API response shape for a project, including its full documents list.

    Separate from Project because the API nests full Document objects
    (avoids the frontend making N follow-up calls to fetch each document),
    while the internal Project model only stores document_ids — a lighter
    representation for internal passing-around.
    """

    id: str
    name: str
    description: str | None
    created_at: datetime
    status: ProjectStatus
    documents: list[Document]
    total_chunk_count: int