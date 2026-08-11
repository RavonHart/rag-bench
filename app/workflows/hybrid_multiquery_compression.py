"""
Hybrid + Multi-Query + Compression pipeline — combines both prior
extensions: expanded/fused retrieval, then compression before generation.
"""

from langgraph.graph import StateGraph, END

from app.workflows.base import PipelineState, start_retrieval_timer, stop_retrieval_timer, generation_node, evaluation_node
from app.retrieval.multi_query import multi_query_retrieve
from app.retrieval.compression import compress_chunks


def retrieval_node(state: PipelineState) -> dict:
    chunks = multi_query_retrieve(
        state["project_id"], state["query"], state["top_k_retrieval"], state["num_sub_queries"]
    )
    return {"retrieved_chunks": chunks}


def compression_node(state: PipelineState) -> dict:
    compressed = compress_chunks(state["query"], state["retrieved_chunks"])
    return {"compressed_chunks": compressed}


def build_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("start_timer", start_retrieval_timer)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("compress", compression_node)
    graph.add_node("stop_timer", stop_retrieval_timer)
    graph.add_node("generate", generation_node)
    graph.add_node("evaluate", evaluation_node)

    graph.set_entry_point("start_timer")
    graph.add_edge("start_timer", "retrieve")
    graph.add_edge("retrieve", "compress")
    graph.add_edge("compress", "stop_timer")
    graph.add_edge("stop_timer", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()