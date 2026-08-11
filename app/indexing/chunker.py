"""
Splits extracted text into chunks using LangChain's RecursiveCharacterTextSplitter.

This is the ONE chunking strategy for the whole app — the design docs are
explicit that chunk size/overlap should be configurable, but the SPLITTING
ALGORITHM itself is frozen (no chunking-strategy comparisons, only
retrieval-strategy comparisons — this stays constant same as embeddings/LLM).
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings


def chunk_text(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[str]:
    """
    Splits text into overlapping chunks.

    chunk_size/chunk_overlap default to core/config.py's settings if not
    passed explicitly — this lets indexing_service call chunk_text(text)
    for the common case, while still allowing an override if a project
    ever needs non-default chunking (not currently exposed via the API,
    but the function signature doesn't block it later).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        # Splits on paragraph breaks first, falling back to sentences,
        # then words, then characters — tries to keep semantically
        # coherent text together rather than cutting mid-sentence.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)

    # Filter out near-empty chunks (e.g. a lone page-break artifact) —
    # these add noise to the index without contributing retrievable content.
    return [c.strip() for c in chunks if c.strip()]