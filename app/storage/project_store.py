"""
Persistence layer for Project and Document.

This is the boundary between SQLAlchemy (DB shape) and Pydantic (domain
shape) — every method here takes/returns Pydantic models from app.models,
never SQLAlchemy table objects. Callers in services/ never see a
ProjectTable or DocumentTable.
"""

import json
from sqlalchemy.orm import Session

from app.core.exceptions import ProjectNotFoundError, DocumentNotFoundError
from app.models.project import Project, Document
from app.models.enums import ProjectStatus, DocumentStatus
from app.storage.db_models import ProjectTable, DocumentTable


def _to_project(row: ProjectTable) -> Project:
    """Convert a SQLAlchemy ProjectTable row into a Pydantic Project."""
    return Project(
        id=row.id,
        name=row.name,
        description=row.description,
        created_at=row.created_at,
        status=ProjectStatus(row.status),
        document_ids=[doc.id for doc in row.documents],
        total_chunk_count=row.total_chunk_count,
    )


def _to_document(row: DocumentTable) -> Document:
    """Convert a SQLAlchemy DocumentTable row into a Pydantic Document."""
    return Document(
        id=row.id,
        project_id=row.project_id,
        filename=row.filename,
        file_path=row.file_path,
        status=DocumentStatus(row.status),
        error_message=row.error_message,
        uploaded_at=row.uploaded_at,
        page_count=row.page_count,
        chunk_count=row.chunk_count,
    )


class ProjectStore:
    """
    All project/document persistence goes through this class.

    Takes a `Session` per method rather than owning its own — the FastAPI
    dependency (get_session) creates one session per request, and this
    store just uses whatever session it's given. Keeps this class stateless
    and easy to test with an in-memory SQLite session.
    """

    def create_project(self, db: Session, project: Project) -> Project:
        row = ProjectTable(
            id=project.id,
            name=project.name,
            description=project.description,
            status=project.status.value,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return _to_project(row)

    def get_project(self, db: Session, project_id: str) -> Project:
        row = db.query(ProjectTable).filter(ProjectTable.id == project_id).first()
        if row is None:
            raise ProjectNotFoundError(f"Project {project_id} not found")
        return _to_project(row)

    def list_projects(self, db: Session) -> list[Project]:
        rows = db.query(ProjectTable).order_by(ProjectTable.created_at.desc()).all()
        return [_to_project(row) for row in rows]

    def delete_project(self, db: Session, project_id: str) -> None:
        row = db.query(ProjectTable).filter(ProjectTable.id == project_id).first()
        if row is None:
            raise ProjectNotFoundError(f"Project {project_id} not found")
        db.delete(row)  # cascade="all, delete-orphan" also removes its documents/experiments
        db.commit()

    def update_project_status(self, db: Session, project_id: str, status: ProjectStatus) -> Project:
        row = db.query(ProjectTable).filter(ProjectTable.id == project_id).first()
        if row is None:
            raise ProjectNotFoundError(f"Project {project_id} not found")
        row.status = status.value
        db.commit()
        db.refresh(row)
        return _to_project(row)

    def add_document(self, db: Session, document: Document) -> Document:
        row = DocumentTable(
            id=document.id,
            project_id=document.project_id,
            filename=document.filename,
            file_path=document.file_path,
            status=document.status.value,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return _to_document(row)

    def get_document(self, db: Session, document_id: str) -> Document:
        row = db.query(DocumentTable).filter(DocumentTable.id == document_id).first()
        if row is None:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        return _to_document(row)

    def update_document_status(
        self,
        db: Session,
        document_id: str,
        status: DocumentStatus,
        error_message: str | None = None,
        page_count: int | None = None,
        chunk_count: int | None = None,
    ) -> Document:
        row = db.query(DocumentTable).filter(DocumentTable.id == document_id).first()
        if row is None:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        row.status = status.value
        if error_message is not None:
            row.error_message = error_message
        if page_count is not None:
            row.page_count = page_count
        if chunk_count is not None:
            row.chunk_count = chunk_count
        db.commit()
        db.refresh(row)
        return _to_document(row)

    def delete_document(self, db: Session, document_id: str) -> None:
        row = db.query(DocumentTable).filter(DocumentTable.id == document_id).first()
        if row is None:
            raise DocumentNotFoundError(f"Document {document_id} not found")
        db.delete(row)
        db.commit()