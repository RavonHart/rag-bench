"""
Cross-encoder reranking — the most expensive but highest-precision
reranking step available in this system.

Unlike dense/BM25 retrieval (which score query and document independently,
then compare), a cross-encoder takes the (query, document) PAIR as a
single input and scores them jointly. This lets it model interactions
between query and document terms that independent scoring can't capture
— at the cost of needing one full model forward pass PER CANDIDATE
(no shared embedding space to shortcut through), same cost shape as the
compression step above.
"""

from sentence_transformers import CrossEncoder

from app.core.config import settings

# Loaded once at module import time, not per-call — cross-encoder models
# are a few hundred MB; reloading from disk on every retrieval call would
# add seconds of latency for no benefit, since the model itself is
# frozen/read-only during inference.
_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, chunks_with_meta: list[tuple[str, str, float]], top_k: int) -> list[tuple[str, str, float]]:
    """
    Scores every (query, chunk) pair with the cross-encoder, re-sorts by
    that score, returns the top_k. This is deliberately the LAST step in
    any pipeline that uses it (after retrieval, after multi-query fusion,
    after compression) — reranking is only worth its cost on an already-
    narrowed candidate set, not the full corpus.
    """
    pairs = [[query, chunk_text] for chunk_text, _, _ in chunks_with_meta]
    scores = _model.predict(pairs)  # higher score = more relevant

    reranked = [
        (chunk_text, source, float(score))
        for (chunk_text, source, _), score in zip(chunks_with_meta, scores)
    ]
    reranked.sort(key=lambda x: x[2], reverse=True)

    return reranked[:top_k]