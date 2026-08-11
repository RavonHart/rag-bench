"""
Builds the final prompt (context + question) and calls the LLM to
produce the generated answer for a pipeline.

This is intentionally the ONLY place retrieved chunks get turned into a
prompt and sent to the LLM for a final answer — every pipeline
(dense, hybrid, multi-query, etc.) converges here after retrieval/
reranking/compression finishes, guaranteeing the "same prompt, same LLM,
only retrieval changes" constraint from the design docs.
"""

from app.llm.client import get_llm_client
from app.llm.prompts import ANSWER_GENERATION_PROMPT


def generate_answer(question: str, chunks_with_meta: list[tuple[str, str, float]]) -> tuple[str, int]:
    """
    Takes the final (post-retrieval, post-reranking) chunk list and
    produces an answer.

    Returns (answer_text, token_usage) — token_usage flows straight into
    PipelineResult.evaluation.token_usage, so the caller (a workflow's
    generation node) doesn't need a separate step to compute it.
    """
    context = "\n\n---\n\n".join(chunk_text for chunk_text, _, _ in chunks_with_meta)
    prompt = ANSWER_GENERATION_PROMPT.format(context=context, question=question)

    client = get_llm_client()
    answer, tokens = client.complete_with_usage(prompt)
    return answer, tokens