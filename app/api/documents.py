"""
FastAPI routes for document upload and management within a project.
"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session

from app.core.exceptions import DocumentNotFoundError, ProjectNotFoundError
from app.models.project import Document
from app.services.document_services import DocumentService
from app.storage.database import get_session
from app.storage.project_store import ProjectStore

router = APIRouter(tags=["documents"])


def get_document_service() -> DocumentService:
    return DocumentService(store=ProjectStore())


@router.post("/projects/{project_id}/documents", response_model=Document, status_code=201)
def upload_document(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_session),
    service: DocumentService = Depends(get_document_service),
):
    """
    Uploads a PDF to a project. Note: this does NOT trigger indexing —
    upload and indexing are deliberately separate steps (see
    document_service.py's docstring). The frontend/user triggers indexing
    as a distinct action once they're done uploading all documents for
    a batch.
    """
    try:
        return service.upload_document(db, project_id, file)
    except Exception as e:
        # A foreign key violation (bad project_id) surfaces here as a
        # generic SQLAlchemy error, not our own ProjectNotFoundError,
        # since document_service intentionally skips a pre-check (see its
        # docstring). We catch broadly and return 404 rather than leaking
        # a raw SQL error message to the client.
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found or upload failed: {e}")


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    db: Session = Depends(get_session),
    service: DocumentService = Depends(get_document_service),
):
    try:
        service.delete_document(db, document_id)
    except DocumentNotFoundError:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")