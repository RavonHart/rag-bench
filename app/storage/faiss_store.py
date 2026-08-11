"""
FAISS index lifecycle: build, save, load, and in-memory caching per project.

Design recap (from our earlier discussion): storage/ owns WHERE an index
lives and HOW it's loaded/cached. indexing/ (built next) owns HOW an index
gets BUILT from PDFs. This file never extracts text or computes embeddings
— it only persists/loads/caches an already-built FAISS index object.

Concurrency note (the thing we agreed to VERIFY, not defer):
FAISS's IndexFlatL2 .search() is read-only and safe to call concurrently
from multiple asyncio tasks, AS LONG AS nothing is concurrently calling
.add() on the same index at the same time. Our usage pattern satisfies
this: an index is fully built once (indexing_service), then only ever
read from during experiments (many concurrent .search() calls via
asyncio.gather, zero concurrent writes). If you later switch to an index
type that mutates during search (unlikely) or add a "re-index while
experiments are running" feature, re-check this assumption.
"""

import os
import pickle

import faiss

from app.core.config import settings
from app.core.exceptions import IndexNotFoundError, IndexBuildError


class FaissStore:
    """
    Owns the in-memory cache of loaded indexes, keyed by project_id.

    Why a cache at all: loading a FAISS index from disk means deserializing
    potentially thousands of vectors — doing that on every single retrieval
    call would dominate latency for no reason, since the index doesn't
    change between experiments on the same project. Load once, reuse.

    Why a plain dict and not something fancier (LRU, TTL eviction): this is
    a personal/local project with a handful of projects open at once, so
    unbounded memory growth from caching every project's index simply
    isn't a real risk here. If this ever ran with many large projects,
    an LRU cache would be the first thing to add — noted, not built now.
    """

    def __init__(self):
        self._cache: dict[str, faiss.Index] = {}
        # FAISS itself doesn't store your original chunk text — it only
        # stores vectors and returns integer positions on search. We keep
        # the actual chunk text in a parallel structure, cached alongside
        # the index and loaded/saved together.
        self._chunk_cache: dict[str, list[str]] = {}
        self._source_cache: dict[str, list[str]] = {}

    def _index_path(self, project_id: str) -> str:
        return os.path.join(settings.index_dir, f"{project_id}.faiss")

    def _chunks_path(self, project_id: str) -> str:
        return os.path.join(settings.index_dir, f"{project_id}_chunks.pkl")

    def _sources_path(self, project_id: str) -> str:
        return os.path.join(settings.index_dir, f"{project_id}_sources.pkl")

    def save_index(self, project_id: str, index: faiss.Index, chunks: list[str], sources: list[str]) -> None:
        """
        Persists a newly-built index to disk AND populates the in-memory
        cache immediately. `sources` must be the same length as `chunks`,
        with sources[i] being the filename chunks[i] came from — this is
        what lets PipelineResult.sources report which document an answer
        was grounded in.
        """
        if len(chunks) != len(sources):
            raise IndexBuildError(
                f"chunks ({len(chunks)}) and sources ({len(sources)}) length mismatch for project {project_id}"
            )

        os.makedirs(settings.index_dir, exist_ok=True)
        try:
            faiss.write_index(index, self._index_path(project_id))
            with open(self._chunks_path(project_id), "wb") as f:
                pickle.dump(chunks, f)
            with open(self._sources_path(project_id), "wb") as f:
                pickle.dump(sources, f)
        except Exception as e:
            raise IndexBuildError(f"Failed to save index for project {project_id}: {e}") from e

        self._cache[project_id] = index
        self._chunk_cache[project_id] = chunks
        self._source_cache[project_id] = sources

    def load_index(self, project_id: str) -> tuple[faiss.Index, list[str], list[str]]:
        """
        Returns (index, chunks, sources) for a project — from cache if
        already loaded this session, otherwise reads from disk and
        populates the cache for next time.
        """
        if project_id in self._cache:
            return self._cache[project_id], self._chunk_cache[project_id], self._source_cache[project_id]

        index_path = self._index_path(project_id)
        chunks_path = self._chunks_path(project_id)
        sources_path = self._sources_path(project_id)

        if not all(os.path.exists(p) for p in (index_path, chunks_path, sources_path)):
            raise IndexNotFoundError(
                f"No index found for project {project_id}. Upload documents and build the index first."
            )

        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        with open(sources_path, "rb") as f:
            sources = pickle.load(f)

        self._cache[project_id] = index
        self._chunk_cache[project_id] = chunks
        self._source_cache[project_id] = sources
        return index, chunks, sources

    def has_index(self, project_id: str) -> bool:
        """Cheap existence check without loading the full index into memory."""
        if project_id in self._cache:
            return True
        return os.path.exists(self._index_path(project_id))

    def evict(self, project_id: str) -> None:
        self._cache.pop(project_id, None)
        self._chunk_cache.pop(project_id, None)
        self._source_cache.pop(project_id, None)


# Single shared instance — import this everywhere rather than instantiating
# FaissStore() again, since the whole point is one process-wide cache.
faiss_store = FaissStore()