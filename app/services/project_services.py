"""
Business logic for project lifecycle.

This is the layer api/projects.py calls into — routes stay thin (parse
request, call service, return response), all actual logic lives here.
ProjectService owns a ProjectStore instance and never touches SQLAlchemy
or raw SQL directly; it only speaks Pydantic models in and out.
"""

from sqlalchemy.orm import Session

from app.models.project import Project, Document, ProjectCreateRequest
from app.models.enums import ProjectStatus
from app.storage.project_store import ProjectStore


class ProjectService:
    def __init__(self, store: ProjectStore):
        self._store = store

    def create_project(self, db: Session, request: ProjectCreateRequest) -> Project:
        """
        Creates a new, empty project. Status starts at EMPTY — it only
        moves to READY once documents are uploaded and indexed
        (that transition happens in document_service / indexing_service,
        not here).
        """
        project = Project(
            name=request.name,
            description=request.description,
            status=ProjectStatus.EMPTY,
        )
        return self._store.create_project(db, project)

    def get_project(self, db: Session, project_id: str) -> Project:
        # No extra logic needed here yet — passthrough to the store.
        # Kept as a service method (not skipped in favor of calling the
        # store directly from the route) so future logic — e.g. permission
        # checks — has an obvious place to go without restructuring callers.
        return self._store.get_project(db, project_id)

    def list_projects(self, db: Session) -> list[Project]:
        return self._store.list_projects(db)

    def delete_project(self, db: Session, project_id: str) -> None:
        # Deleting the DB rows is enough for project metadata — cascade
        # delete handles documents/experiments. The project's FAISS index
        # files on disk are a separate concern, cleaned up by whoever
        # calls this (see api/projects.py) via faiss_store, not here —
        # ProjectService shouldn't need to know FAISS exists.
        self._store.delete_project(db, project_id)

    def get_project_with_documents(self, db: Session, project_id: str) -> tuple[Project, list[Document]]:
        """
        Convenience method for building a ProjectResponse, which nests
        full Document objects. Fetches each document individually rather
        than adding a new store method, since document fetching logic
        already lives in DocumentService — see document_service.py.
        """
        project = self._store.get_project(db, project_id)
        documents = [self._store.get_document(db, doc_id) for doc_id in project.document_ids]
        return project, documents

    def update_status(self, db: Session, project_id: str, status: ProjectStatus) -> Project:
        """
        Public entry point for updating a project's status.

        This exists specifically so other services (e.g. IndexingService)
        never need to reach into self._store directly — that would leak
        the store's internals across a service boundary. Anything that
        needs to change a project's status goes through this method.
        """
        return self._store.update_project_status(db, project_id, status)