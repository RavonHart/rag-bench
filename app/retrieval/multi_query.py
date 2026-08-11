"""
Multi-Query expansion — uses the LLM to generate several paraphrased
versions of the user's question, retrieves for each, then merges results.

Why this helps: a single query phrasing might miss relevant chunks that
use different terminology for the same concept. Generating multiple
phrasings and retrieving for each increases the chance of surfacing
chunks that a single-query search would miss.
"""

from app.llm.client import get_llm_client
from app.retrieval.hybrid import hybrid_retrieve


_EXPANSION_PROMPT = """You are helping improve document retrieval. Given a user's question, \
generate {num_queries} alternative phrasings that ask the same thing in different words. \
Return ONLY the alternative questions, one per line, no numbering or extra text.

Original question: {question}"""


def expand_query(question: str, num_queries: int) -> list[str]:
    """
    Returns num_queries alternative phrasings of the question, generated
    by the LLM. The original question is NOT included in this return
    value — callers that want the original included should add it
    themselves (multi_query_retrieve does exactly this).
    """
    client = get_llm_client()
    prompt = _EXPANSION_PROMPT.format(num_queries=num_queries, question=question)
    response_text = client.complete(prompt)

    # Split on newlines, strip whitespace, drop any empty lines the LLM
    # might produce.
    alternatives = [line.strip() for line in response_text.split("\n") if line.strip()]
    return alternatives[:num_queries]  # guard against the LLM producing more than asked


def multi_query_retrieve(project_id: str, query: str, top_k: int, num_sub_queries: int) -> list[tuple[str, str, float]]:
    """
    Retrieves using the original query PLUS several LLM-generated
    paraphrasings, merging all results via RRF (reusing the same fusion
    logic hybrid.py uses, since it's the same problem — combining
    multiple ranked lists into one).
    """
    from app.retrieval.hybrid import _reciprocal_rank_fusion

    all_queries = [query] + expand_query(query, num_sub_queries)

    all_results = [hybrid_retrieve(project_id, q, top_k) for q in all_queries]

    # Fold all result lists into one via repeated pairwise fusion.
    fused = all_results[0]
    for results in all_results[1:]:
        fused = _reciprocal_rank_fusion(fused, results)

    return fused[:top_k]