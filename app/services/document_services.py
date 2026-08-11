"""
Business logic for document upload and lifecycle within a project.

Deliberately does NOT do PDF extraction, chunking, or embedding itself —
that's indexing_service.py's job (not yet built). This service only
handles the "save the uploaded file, create the DB record, track status"
part of a document's life. Keeping upload separate from processing means
you can add documents to a project without immediately triggering a
(possibly slow) re-index — useful once you want to batch-upload multiple
PDFs before indexing once.
"""

import os
import shutil
import uuid

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.project import Document
from app.models.enums import DocumentStatus
from app.storage.project_store import ProjectStore


class DocumentService:
    def __init__(self, store: ProjectStore):
        self._store = store

    def upload_document(self, db: Session, project_id: str, file: UploadFile) -> Document:
        """
        Saves the uploaded PDF to disk under uploads/{project_id}/ and
        creates a Document record with status=UPLOADED.

        Note: this does NOT check that project_id exists — ProjectStore's
        add_document will hit a foreign key constraint and raise if it
        doesn't. Relying on the DB constraint here rather than an extra
        existence check keeps this method from doing a redundant lookup.
        """
        project_upload_dir = os.path.join(settings.upload_dir, project_id)
        os.makedirs(project_upload_dir, exist_ok=True)

        # Prefix with a uuid to avoid filename collisions if two documents
        # in the same project happen to share a filename.
        safe_filename = f"{uuid.uuid4().hex}_{file.filename}"
        file_path = os.path.join(project_upload_dir, safe_filename)

        with open(file_path, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)

        document = Document(
            project_id=project_id,
            filename=file.filename,
            file_path=file_path,
            status=DocumentStatus.UPLOADED,
        )
        return self._store.add_document(db, document)

    def get_document(self, db: Session, document_id: str) -> Document:
        return self._store.get_document(db, document_id)

    def delete_document(self, db: Session, document_id: str) -> None:
        """
        Deletes both the DB record and the file on disk. Order matters:
        delete the DB row first — if that fails (e.g. document doesn't
        exist), we never touch the filesystem. If file deletion fails
        after a successful DB delete, we don't roll back the DB delete;
        an orphaned file on disk is a much smaller problem than a
        document record that can't be deleted because of a flaky
        filesystem error.
        """
        document = self._store.get_document(db, document_id)
        self._store.delete_document(db, document_id)

        if os.path.exists(document.file_path):
            os.remove(document.file_path)

    def mark_processing(self, db: Session, document_id: str) -> Document:
        return self._store.update_document_status(db, document_id, DocumentStatus.PROCESSING)

    def mark_indexed(self, db: Session, document_id: str, page_count: int, chunk_count: int) -> Document:
        return self._store.update_document_status(
            db, document_id, DocumentStatus.INDEXED,
            page_count=page_count, chunk_count=chunk_count,
        )

    def mark_failed(self, db: Session, document_id: str, error_message: str) -> Document:
        return self._store.update_document_status(
            db, document_id, DocumentStatus.FAILED, error_message=error_message,
        )