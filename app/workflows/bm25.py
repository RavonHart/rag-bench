"""
BM25 (pure lexical) pipeline — identical shape to Dense, only the
retrieval node differs. This is the clearest illustration of why we
isolated each strategy as its own file rather than one parameterized
graph: the STRUCTURE is identical, only ONE node's implementation swaps.
"""

from langgraph.graph import StateGraph, END

from app.workflows.base import PipelineState, start_retrieval_timer, stop_retrieval_timer, generation_node, evaluation_node
from app.retrieval.bm25 import bm25_retrieve


def retrieval_node(state: PipelineState) -> dict:
    chunks = bm25_retrieve(state["project_id"], state["query"], state["top_k_retrieval"])
    return {"retrieved_chunks": chunks}


def build_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("start_timer", start_retrieval_timer)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("stop_timer", stop_retrieval_timer)
    graph.add_node("generate", generation_node)
    graph.add_node("evaluate", evaluation_node)

    graph.set_entry_point("start_timer")
    graph.add_edge("start_timer", "retrieve")
    graph.add_edge("retrieve", "stop_timer")
    graph.add_edge("stop_timer", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()