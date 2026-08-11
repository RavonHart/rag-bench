"""
Hybrid + Compression pipeline — the first pipeline with a THIRD node
between retrieval and generation. This is where the graph topology
actually starts to diverge from the simpler pipelines, not just the
retrieval node's internals.
"""

from langgraph.graph import StateGraph, END

from app.workflows.base import PipelineState, start_retrieval_timer, stop_retrieval_timer, generation_node, evaluation_node
from app.retrieval.hybrid import hybrid_retrieve
from app.retrieval.compression import compress_chunks


def retrieval_node(state: PipelineState) -> dict:
    chunks = hybrid_retrieve(state["project_id"], state["query"], state["top_k_retrieval"])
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
    # Timer stops AFTER compression — compression is part of "retrieval
    # latency" in our metric definition, since it happens before generation
    # and is a retrieval-side processing cost, not a generation cost.
    graph.add_edge("compress", "stop_timer")
    graph.add_edge("stop_timer", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()