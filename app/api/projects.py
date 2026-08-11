"""
FastAPI routes for project management.

Rule from CLAUDE.md: routes contain NO business logic — parse the request,
call the service, return the response. If you ever find yourself writing
an if/else or a loop here, that logic belongs in project_service.py instead.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.exceptions import ProjectNotFoundError
from app.models.project import ProjectCreateRequest, ProjectResponse
from app.services.project_services import ProjectService
from app.storage.database import get_session
from app.storage.project_store import ProjectStore
from app.core.exceptions import DocumentProcessingError, IndexBuildError
from app.services.document_services import DocumentService
from app.services.indexing_services import IndexingService
from app.storage.faiss_store import faiss_store

router = APIRouter(prefix="/projects", tags=["projects"])


def get_project_service() -> ProjectService:
    """
    FastAPI dependency that constructs a ProjectService per request.

    Instantiating ProjectStore() here (rather than importing a shared
    singleton) is fine because ProjectStore is stateless — it holds no
    instance data, just methods that take a `db: Session` argument. A new
    instance per request costs nothing.
    """
    return ProjectService(store=ProjectStore())

def get_indexing_service() -> IndexingService:
    """
    Constructs an IndexingService per request, wiring together the two
    services and the shared faiss_store singleton it needs.

    Note: faiss_store here is the SHARED singleton instance from
    faiss_store.py (not a fresh FaissStore()) — unlike ProjectStore/
    DocumentStore, which are stateless and fine to re-instantiate per
    request, FaissStore's whole purpose is a process-wide in-memory
    cache. Instantiating a fresh one per request would defeat that cache
    entirely.
    """
    return IndexingService(
        document_service=DocumentService(store=ProjectStore()),
        project_service=ProjectService(store=ProjectStore()),
        faiss_store=faiss_store,
    )

def _to_response(project, documents) -> ProjectResponse:
    """Shared helper to build the nested ProjectResponse shape from a
    Project + its Documents — used by every route that returns a project."""
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        created_at=project.created_at,
        status=project.status,
        documents=documents,
        total_chunk_count=project.total_chunk_count,
    )


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(
    request: ProjectCreateRequest,
    db: Session = Depends(get_session),
    service: ProjectService = Depends(get_project_service),
):
    project = service.create_project(db, request)
    # A brand-new project has no documents yet — pass an empty list rather
    # than calling get_project_with_documents, which would do a wasted query.
    return _to_response(project, documents=[])


@router.get("", response_model=list[ProjectResponse])
def list_projects(
    db: Session = Depends(get_session),
    service: ProjectService = Depends(get_project_service),
):
    projects = service.list_projects(db)
    responses = []
    for project in projects:
        _, documents = service.get_project_with_documents(db, project.id)
        responses.append(_to_response(project, documents))
    return responses

@router.post("/{project_id}/index", status_code=200)
def index_project(
    project_id: str,
    db: Session = Depends(get_session),
    indexing_service: IndexingService = Depends(get_indexing_service),
):
    """
    Triggers (re-)indexing of a project from all its currently-uploaded
    documents. Synchronous, matching our /experiments/run decision — for
    a personal project's document collection sizes, blocking until
    indexing completes is simpler than adding polling infrastructure for
    a problem (long-running background jobs) we don't actually have yet.
    """
    try:
        indexing_service.index_project(db, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
    except DocumentProcessingError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except IndexBuildError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"status": "indexed", "project_id": project_id}

@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: str,
    db: Session = Depends(get_session),
    service: ProjectService = Depends(get_project_service),
):
    try:
        project, documents = service.get_project_with_documents(db, project_id)
    except ProjectNotFoundError:
        # Convert our domain exception into the HTTP-layer exception here —
        # this translation belongs in api/, not in the service, since the
        # service shouldn't know or care that it's being called over HTTP.
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
    return _to_response(project, documents)


@router.delete("/{project_id}", status_code=204)
def delete_project(
    project_id: str,
    db: Session = Depends(get_session),
    service: ProjectService = Depends(get_project_service),
):
    try:
        service.delete_project(db, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
    # 204 No Content — nothing to return on successful delete.