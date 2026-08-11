"""
Hybrid retrieval — combines dense and BM25 results using Reciprocal Rank
Fusion (RRF), a standard technique for merging ranked lists from
different scoring systems.

Why RRF specifically (not just averaging normalized scores): dense
distances and BM25 scores live on completely different, incomparable
scales (L2 distance vs. term-frequency score) — averaging them directly
would be mixing apples and oranges. RRF sidesteps this entirely by only
looking at RANK POSITION within each list, not the raw scores themselves.
"""

from app.retrieval.dense import dense_retrieve
from app.retrieval.bm25 import bm25_retrieve


def _reciprocal_rank_fusion(
    dense_results: list[tuple[str, str, float]],
    bm25_results: list[tuple[str, str, float]],
    k: int = 60,
) -> list[tuple[str, str, float]]:
    """
    RRF formula: score(chunk) = sum over each ranked list of 1 / (k + rank)

    k=60 is the standard constant from the original RRF paper — it
    dampens the impact of rank 1 vs rank 2 being a huge score gap,
    smoothing the fusion. Not tuned for this project specifically;
    it's the well-established default.

    Chunks are deduplicated by TEXT (a chunk appearing in both lists gets
    its scores from both summed, ranking it higher — which is the whole
    point: chunks both retrieval methods agree on should rank highest).
    """
    scores: dict[str, float] = {}
    chunk_lookup: dict[str, tuple[str, str]] = {}  # chunk_text -> (chunk_text, source)

    for rank, (chunk, source, _) in enumerate(dense_results):
        scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (k + rank + 1)
        chunk_lookup[chunk] = (chunk, source)

    for rank, (chunk, source, _) in enumerate(bm25_results):
        scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (k + rank + 1)
        chunk_lookup[chunk] = (chunk, source)

    fused = [(chunk_lookup[chunk][0], chunk_lookup[chunk][1], score) for chunk, score in scores.items()]
    fused.sort(key=lambda x: x[2], reverse=True)
    return fused


def hybrid_retrieve(project_id: str, query: str, top_k: int) -> list[tuple[str, str, float]]:
    """
    Retrieves via both dense and BM25 (each fetching top_k independently),
    then fuses via RRF and returns the top_k fused results.

    Fetching top_k from EACH sub-method (not top_k/2 each) before fusing
    is intentional — under-fetching from either method would bias the
    fusion toward whichever method happened to get more candidates in,
    rather than letting RRF fairly combine two full-strength rankings.
    """
    dense_results = dense_retrieve(project_id, query, top_k)
    bm25_results = bm25_retrieve(project_id, query, top_k)

    fused = _reciprocal_rank_fusion(dense_results, bm25_results)
    return fused[:top_k]