"""
Orchestrates the full document processing pipeline:
PDF → extract text → chunk → embed → build/update FAISS index.

This is the layer that ties together indexing/ (extraction, chunking,
embedding) and storage/faiss_store.py (index persistence), while updating
document/project status via document_service and project_service along
the way. No FastAPI or HTTP concerns here — this is pure orchestration
logic, callable from api/documents.py or a future background task.
"""

import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.core.exceptions import DocumentProcessingError, IndexBuildError
from app.indexing.pdf_extractor import extract_text
from app.indexing.chunker import chunk_text
from app.indexing.embedder import embed_texts
from app.models.enums import ProjectStatus
from app.services.document_services import DocumentService
from app.services.project_services import ProjectService
from app.storage.faiss_store import FaissStore


class IndexingService:
    def __init__(
        self,
        document_service: DocumentService,
        project_service: ProjectService,
        faiss_store: FaissStore,
    ):
        self._documents = document_service
        self._projects = project_service
        self._faiss = faiss_store

    def index_project(self, db: Session, project_id: str) -> None:
        """
        Builds (or rebuilds) the FAISS index for a project from ALL of its
        currently-uploaded documents.

        Design choice: this re-indexes the WHOLE project from scratch every
        time, rather than incrementally adding new documents to an existing
        index. Simpler to reason about and correct by construction (no risk
        of stale/duplicate vectors from a partial incremental update) — at
        the cost of re-processing already-indexed documents when only one
        new one was added. Acceptable for V1's scale; incremental indexing
        would be the first optimization if re-indexing ever becomes slow.
        """
        project, documents = self._projects.get_project_with_documents(db, project_id)

        if not documents:
            raise DocumentProcessingError(f"Project {project_id} has no documents to index")

        self._projects.update_status(db, project_id, ProjectStatus.INDEXING)

        all_chunks: list[str] = []
        # Tracks which document each chunk came from, in the same order as
        # all_chunks — needed later so PipelineResult.sources can report
        # "this answer used chunks from document X" rather than just raw text.
        chunk_sources: list[str] = []

        try:
            for document in documents:
                self._documents.mark_processing(db, document.id)

                try:
                    extracted = extract_text(document.file_path)
                    chunks = chunk_text(extracted.text)
                except DocumentProcessingError as e:
                    # One bad document shouldn't abort indexing the whole
                    # project — mark it failed and continue with the rest.
                    # This mirrors the failure-isolation principle we
                    # applied to pipeline execution, applied here to
                    # document processing instead.
                    self._documents.mark_failed(db, document.id, str(e))
                    continue

                all_chunks.extend(chunks)
                chunk_sources.extend([document.filename] * len(chunks))

                self._documents.mark_indexed(
                    db, document.id, page_count=extracted.page_count, chunk_count=len(chunks)
                )

            if not all_chunks:
                # Every document failed extraction — nothing to build an
                # index from. This is a real failure, not a partial success.
                raise IndexBuildError(f"No chunks extracted from any document in project {project_id}")

            embeddings = embed_texts(all_chunks)
            index = self._build_faiss_index(embeddings)

            # Note: chunk_sources isn't passed to faiss_store.save_index
            # yet — faiss_store currently only persists chunk TEXT, not
            # source filenames. Flagged below; needs a follow-up.
            self._faiss.save_index(project_id, index, all_chunks, chunk_sources)

            self._projects.update_status(db, project_id, ProjectStatus.READY)

        except Exception:
            self._projects.update_status(db, project_id, ProjectStatus.ERROR)
            raise

    def _build_faiss_index(self, embeddings: list[list[float]]) -> faiss.Index:
        """
        Builds a flat (brute-force) L2 index — the simplest FAISS index
        type, exact search with no approximation. Appropriate for V1's
        scale (a personal project's document collections are small enough
        that exact search is fast); IVF/HNSW approximate indexes trade
        accuracy for speed at much larger scale, which isn't a problem
        we have yet.
        """
        dimension = len(embeddings[0])
        index = faiss.IndexFlatL2(dimension)
        vectors = np.array(embeddings, dtype="float32")
        index.add(vectors)
        return index