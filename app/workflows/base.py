"""
Shared LangGraph state schema and helper node functions used across all
seven pipeline workflows.

Why a shared base file: every pipeline (Dense, BM25, Hybrid, ... up to
the most complex Hybrid+MultiQuery+Compression+CrossEncoder) is really
the SAME state flowing through a DIFFERENT sequence of nodes. Defining
the state shape once here means every workflow file only needs to define
which nodes it uses and how they're wired — not redefine the state.
"""

import time
from typing import TypedDict

from app.llm.generator import generate_answer
from app.evaluation.ragas_runner import run_ragas
from app.core.exceptions import RAGBenchError


class PipelineState(TypedDict, total=False):
    """
    The state object that flows through every LangGraph pipeline node.

    total=False means all fields are optional at the TypedDict level —
    necessary because different pipelines populate different subsets
    (e.g. Dense never sets sub_queries; only Multi-Query pipelines do).
    Each node reads what it needs and writes what it produces; LangGraph
    merges each node's return dict into the running state.
    """
    # --- inputs, set before the graph runs ---
    project_id: str
    query: str
    top_k_retrieval: int
    top_k_final: int
    num_sub_queries: int

    # --- populated as nodes execute ---
    sub_queries: list[str]                          # multi-query pipelines only
    retrieved_chunks: list[tuple[str, str, float]]   # (chunk_text, source, score)
    compressed_chunks: list[tuple[str, str, float]]  # compression pipelines only
    reranked_chunks: list[tuple[str, str, float]]    # cross-encoder pipelines only

    # --- timing, accumulated across nodes ---
    retrieval_start_time: float
    retrieval_latency_ms: float
    generation_start_time: float
    generation_latency_ms: float

    # --- outputs ---
    generated_answer: str
    token_usage: int
    evaluation_scores: dict[str, float]

    # --- error tracking ---
    error: str | None


def start_retrieval_timer(state: PipelineState) -> dict:
    """First node in every graph — records when retrieval begins."""
    return {"retrieval_start_time": time.time()}


def stop_retrieval_timer(state: PipelineState) -> dict:
    """Called right after the LAST retrieval-related node (which varies
    per pipeline — could be raw retrieval, or after compression/reranking)."""
    elapsed_ms = (time.time() - state["retrieval_start_time"]) * 1000
    return {"retrieval_latency_ms": elapsed_ms}


def generation_node(state: PipelineState) -> dict:
    """
    Shared generation node used by EVERY pipeline — this is what
    guarantees the "same prompt, same LLM, only retrieval changes"
    constraint. Picks the most-processed chunk list available: reranked
    > compressed > raw retrieved, so pipelines that skip a stage
    (e.g. Dense has no compression/reranking) still generate correctly
    from whatever chunks they DO have.
    """
    chunks = (
        state.get("reranked_chunks")
        or state.get("compressed_chunks")
        or state.get("retrieved_chunks")
        or []
    )

    start = time.time()
    try:
        answer, tokens = generate_answer(state["query"], chunks)
    except Exception as e:
        return {"error": f"Generation failed: {e}"}

    elapsed_ms = (time.time() - start) * 1000

    return {
        "generated_answer": answer,
        "token_usage": tokens,
        "generation_latency_ms": elapsed_ms,
    }


def evaluation_node(state: PipelineState) -> dict:
    """
    Shared evaluation node — runs RAGAS on whatever answer/chunks the
    pipeline produced. Also shared across all pipelines for the same
    reason generation_node is: consistent evaluation methodology
    regardless of which retrieval strategy ran.
    """
    if state.get("error"):
        # Don't evaluate a failed generation — nothing meaningful to score.
        return {}

    chunks = (
        state.get("reranked_chunks")
        or state.get("compressed_chunks")
        or state.get("retrieved_chunks")
        or []
    )
    context_texts = [chunk_text for chunk_text, _, _ in chunks]

    try:
        scores = run_ragas(state["query"], state["generated_answer"], context_texts)
    except Exception as e:
        # Evaluation failing shouldn't erase a successful generation —
        # the pipeline still produced a real answer, just without scores.
        return {"error": f"Evaluation failed: {e}"}

    return {"evaluation_scores": scores}