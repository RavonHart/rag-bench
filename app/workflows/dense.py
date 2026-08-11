"""
Dense retrieval pipeline — the simplest workflow: retrieve, generate, evaluate.
No multi-query, no compression, no reranking.
"""

from langgraph.graph import StateGraph, END

from app.workflows.base import PipelineState, start_retrieval_timer, stop_retrieval_timer, generation_node, evaluation_node
from app.retrieval.dense import dense_retrieve


def retrieval_node(state: PipelineState) -> dict:
    chunks = dense_retrieve(state["project_id"], state["query"], state["top_k_retrieval"])
    return {"retrieved_chunks": chunks}


def build_graph():
    """
    Builds and compiles the Dense pipeline graph.

    Called once at registry load time (see registry/pipeline_registry.py),
    not per-request — LangGraph's compiled graph is reusable across many
    invocations, so recompiling per-request would be wasted work.
    """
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