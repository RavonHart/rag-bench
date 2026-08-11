"""
The full pipeline — Hybrid + Multi-Query + Compression + Cross-Encoder.
Most expensive, most complex graph: four processing stages between the
query coming in and generation starting.
"""

from langgraph.graph import StateGraph, END

from app.workflows.base import PipelineState, start_retrieval_timer, stop_retrieval_timer, generation_node, evaluation_node
from app.retrieval.multi_query import multi_query_retrieve
from app.retrieval.compression import compress_chunks
from app.retrieval.cross_encoder import rerank


def retrieval_node(state: PipelineState) -> dict:
    chunks = multi_query_retrieve(
        state["project_id"], state["query"], state["top_k_retrieval"], state["num_sub_queries"]
    )
    return {"retrieved_chunks": chunks}


def compression_node(state: PipelineState) -> dict:
    compressed = compress_chunks(state["query"], state["retrieved_chunks"])
    return {"compressed_chunks": compressed}


def rerank_node(state: PipelineState) -> dict:
    # Reranks the COMPRESSED chunks (not the raw retrieved ones) — reranking
    # after compression means the cross-encoder scores shorter, already-
    # filtered passages rather than full noisy chunks, and it's operating
    # on fewer candidates if compression dropped any as NOT_RELEVANT.
    reranked = rerank(state["query"], state["compressed_chunks"], state["top_k_final"])
    return {"reranked_chunks": reranked}


def build_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("start_timer", start_retrieval_timer)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("compress", compression_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("stop_timer", stop_retrieval_timer)
    graph.add_node("generate", generation_node)
    graph.add_node("evaluate", evaluation_node)

    graph.set_entry_point("start_timer")
    graph.add_edge("start_timer", "retrieve")
    graph.add_edge("retrieve", "compress")
    graph.add_edge("compress", "rerank")
    graph.add_edge("rerank", "stop_timer")
    graph.add_edge("stop_timer", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()