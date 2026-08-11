"""
Contextual compression — uses the LLM to extract only the sentences/
passages from each retrieved chunk that are actually relevant to the
query, discarding the rest.

Why this exists: retrieved chunks are fixed-size text windows that often
contain irrelevant surrounding text alongside the genuinely relevant
part. Compression trims that noise before it reaches the generation step,
which can improve faithfulness (less irrelevant context for the LLM to
get confused by) at the cost of extra LLM calls (one per chunk).
"""

from app.llm.client import get_llm_client

_COMPRESSION_PROMPT = """Given the question and a retrieved passage, extract ONLY the sentences \
from the passage that are directly relevant to answering the question. \
If nothing in the passage is relevant, respond with exactly: NOT_RELEVANT

Question: {question}

Passage: {passage}"""


def compress_chunks(query: str, chunks_with_meta: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    """
    Runs each retrieved chunk through the LLM to extract only relevant
    content. Chunks that come back NOT_RELEVANT are dropped entirely —
    this is where compressed_chunk_count (fewer than retrieved_chunk_count)
    comes from in EvaluationResult.

    Cost note (flagged, not hidden): this is one LLM call PER CHUNK. For
    top_k=10, that's 10 additional LLM calls on top of the final answer
    generation call. This is the real latency/cost trade-off compression
    pipelines make — worth watching in practice, not just in theory.
    """
    client = get_llm_client()
    compressed = []

    for chunk_text, source, score in chunks_with_meta:
        prompt = _COMPRESSION_PROMPT.format(question=query, passage=chunk_text)
        result = client.complete(prompt).strip()

        if result != "NOT_RELEVANT" and result:
            compressed.append((result, source, score))

    return compressed