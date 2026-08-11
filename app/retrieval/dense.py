"""
Dense (embedding-based) retrieval — the simplest retrieval strategy.

Embeds the query, searches the FAISS index for nearest neighbors by
vector distance. This is the baseline every other pipeline is compared
against.
"""

from app.indexing.embedder import embed_query
from app.storage.faiss_store import faiss_store


def dense_retrieve(project_id: str, query: str, top_k: int) -> list[tuple[str, str, float]]:
    """
    Returns the top_k most similar chunks to the query.

    Return shape is a list of (chunk_text, source_filename, distance)
    tuples — distance is FAISS's raw L2 distance (LOWER = more similar,
    the opposite of a similarity score). Callers that need a 0-1
    similarity score should convert; kept raw here since converting
    changes meaning depending on downstream use (ranking vs. display).
    """
    index, chunks, sources = faiss_store.load_index(project_id)

    query_vector = embed_query(query)

    import numpy as np
    query_array = np.array([query_vector], dtype="float32")

    # FAISS search returns (distances, indices) as parallel arrays.
    # indices are positions into the chunks/sources lists we cached
    # alongside the index at build time.
    distances, indices = index.search(query_array, top_k)

    results = []
    for distance, idx in zip(distances[0], indices[0]):
        if idx == -1:
            # FAISS pads with -1 if the index has fewer than top_k vectors
            # total — skip these rather than indexing chunks[-1] by accident.
            continue
        results.append((chunks[idx], sources[idx], float(distance)))

    return results