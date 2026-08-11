"""
Central registry mapping pipeline keys to their PipelineSpec metadata and
compiled LangGraph builder.

This is the ONE place all seven pipelines are wired together — api/pipelines.py
(GET /pipelines) reads PipelineSpec metadata from here, and
experiment_orchestrator.py (next major piece) looks up compiled graphs
here to run them. Per CLAUDE.md: this is a static registry, NOT a dynamic
pipeline builder — adding an 8th pipeline means adding one entry here and
one new workflow file, not building a runtime pipeline-construction UI.
"""

from dataclasses import dataclass
from typing import Callable

from app.models.pipeline import PipelineSpec, PipelineConfig
from app.workflows import (
    dense,
    bm25,
    hybrid,
    hybrid_multiquery,
    hybrid_compression,
    hybrid_multiquery_compression,
    hybrid_multiquery_compression_crossencoder,
)


@dataclass
class RegisteredPipeline:
    """
    Pairs a PipelineSpec (metadata, Pydantic — safe to serialize into API
    responses) with its compiled LangGraph object (NOT Pydantic — this is
    why PipelineSpec itself never tried to hold the graph directly, see
    our earlier discussion when we built models/pipeline.py).
    """
    spec: PipelineSpec
    graph: object  # compiled LangGraph — typed loosely since langgraph doesn't export a clean public type for this


def _build_registry() -> dict[str, RegisteredPipeline]:
    """
    Builds every pipeline's compiled graph ONCE at import time (not per
    request) — compiling a LangGraph graph has real cost, and the graph
    itself is stateless/reusable across many invocations.
    """
    entries = [
        RegisteredPipeline(
            spec=PipelineSpec(
                key="dense",
                name="Dense Retrieval",
                description="Pure embedding-based similarity search.",
            ),
            graph=dense.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="bm25",
                name="BM25",
                description="Pure lexical/keyword-based retrieval.",
            ),
            graph=bm25.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="hybrid",
                name="Hybrid Retrieval",
                description="Dense + BM25 combined via Reciprocal Rank Fusion.",
            ),
            graph=hybrid.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="hybrid_multiquery",
                name="Hybrid + Multi-Query",
                description="Hybrid retrieval across multiple LLM-generated query paraphrasings.",
                uses_multi_query=True,
            ),
            graph=hybrid_multiquery.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="hybrid_compression",
                name="Hybrid + Compression",
                description="Hybrid retrieval with LLM-based contextual compression of retrieved chunks.",
                uses_compression=True,
            ),
            graph=hybrid_compression.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="hybrid_multiquery_compression",
                name="Hybrid + Multi-Query + Compression",
                description="Multi-query hybrid retrieval with contextual compression.",
                uses_multi_query=True,
                uses_compression=True,
            ),
            graph=hybrid_multiquery_compression.build_graph(),
        ),
        RegisteredPipeline(
            spec=PipelineSpec(
                key="hybrid_multiquery_compression_crossencoder",
                name="Hybrid + Multi-Query + Compression + Cross-Encoder",
                description="The full pipeline: multi-query hybrid retrieval, contextual compression, and cross-encoder reranking.",
                uses_multi_query=True,
                uses_compression=True,
                uses_cross_encoder=True,
            ),
            graph=hybrid_multiquery_compression_crossencoder.build_graph(),
        ),
    ]

    return {entry.spec.key: entry for entry in entries}


# Built once at module import time — this is THE registry, imported
# everywhere else as PIPELINES.
PIPELINES: dict[str, RegisteredPipeline] = _build_registry()


def get_pipeline(key: str) -> RegisteredPipeline:
    """Looks up a single pipeline by key, raising a clear error if unknown."""
    from app.core.exceptions import PipelineNotFoundError

    if key not in PIPELINES:
        raise PipelineNotFoundError(f"No pipeline registered with key '{key}'")
    return PIPELINES[key]


def list_pipeline_specs() -> list[PipelineSpec]:
    """Returns just the metadata for every registered pipeline — this is
    exactly what GET /pipelines needs to return to the frontend."""
    return [entry.spec for entry in PIPELINES.values()]