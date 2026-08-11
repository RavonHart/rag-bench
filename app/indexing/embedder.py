"""
Wraps the single embedding model used across the whole app.

Frozen design constraint: exactly ONE embedding model, no comparisons.
This file is the one place that constraint is enforced in code — nothing
else should import an embedding client directly.
"""

from openai import OpenAI

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError

_client = OpenAI(api_key=settings.llm_api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embeds a batch of text chunks, returning one vector per input text
    in the same order.

    Batched in a single API call rather than one call per chunk — this
    matters for both latency (network round-trips) and cost (some
    providers price batched embedding calls more favorably). OpenAI's
    embeddings endpoint accepts a list natively.
    """
    if not texts:
        return []

    try:
        response = _client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
        )
    except Exception as e:
        raise DocumentProcessingError(f"Embedding request failed: {e}") from e

    # response.data is returned in the SAME ORDER as the input list — this
    # ordering guarantee is what lets us zip chunks to vectors safely in
    # indexing_service without needing to match by ID.
    return [item.embedding for item in response.data]


def embed_query(query: str) -> list[float]:
    """
    Embeds a single query string at retrieval time.

    Kept as a separate function from embed_texts (rather than callers
    doing embed_texts([query])[0]) so retrieval code reads clearly — this
    is a distinct operation (one query, at search time) from indexing
    (many chunks, at build time), even though the underlying API call
    is the same shape.
    """
    return embed_texts([query])[0]