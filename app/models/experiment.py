"""
Domain models for a full experiment run: the request, each pipeline's
individual result, and the aggregate.

This is the file our failure-isolation design decision lives in —
PipelineResult.status/error_type/error_message are what let one pipeline
fail without aborting the whole experiment.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import ExperimentStatus, PipelineResultStatus


class EvaluationResult(BaseModel):
    """
    RAGAS scores + operational metrics for one pipeline's output.

    RAGAS metrics are 0.0–1.0 scores (higher = better). They're kept as
    plain floats rather than a stricter bounded type — RAGAS occasionally
    returns NaN on malformed inputs, and forcing strict bounds here would
    make that a validation crash instead of a value you can inspect and
    handle downstream.
    """

    # --- RAGAS metrics ---
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    
    

    # --- Operational metrics ---
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    total_runtime_ms: float | None = None
    token_usage: int | None = None
    retrieved_chunk_count: int | None = None
    compressed_chunk_count: int | None = None  # None if pipeline doesn't use compression


class PipelineResult(BaseModel):
    """
    The outcome of running ONE pipeline within an experiment.

    status is the field that makes failure isolation work: the orchestrator
    wraps each pipeline's execution in a try/except and always produces a
    PipelineResult — either SUCCESS with data populated, or FAILED with
    error_type/error_message populated and the data fields left None.
    Nothing downstream (evaluation, dashboard) needs a separate code path
    for "pipeline crashed" — it just checks .status.
    """

    pipeline_key: str  # matches PipelineSpec.key, e.g. "hybrid_multiquery"
    status: PipelineResultStatus

    # --- populated only when status == SUCCESS ---
    generated_answer: str | None = None
    retrieved_chunks: list[str] | None = None
    sources: list[str] | None = None  # e.g. filenames/page refs the chunks came from
    evaluation: EvaluationResult | None = None
    langsmith_trace_url: str | None = None

    # --- populated only when status == FAILED ---
    error_type: str | None = None     # e.g. "TimeoutError", "OpenAIError"
    error_message: str | None = None  # human-readable detail for the dashboard


class ExperimentRunRequest(BaseModel):
    """Request body for POST /experiments/run."""

    project_id: str
    question: str
    pipeline_keys: list[str] = Field(
        ..., description="Which registered pipelines to run, by key, e.g. ['dense', 'bm25', 'hybrid']."
    )
    config: dict[str, object] | None = Field(
        default=None,
        description="Optional overrides applied to every selected pipeline's default PipelineConfig.",
    )


class Experiment(BaseModel):
    """
    A completed experiment: the question asked, every pipeline's result,
    and overall status.

    Because /experiments/run is SYNCHRONOUS, an Experiment object is only
    ever constructed after all pipelines have finished (successfully or
    not) — there's no "in-progress" Experiment sitting in the store.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    project_id: str
    question: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: ExperimentStatus
    results: list[PipelineResult] = Field(default_factory=list)
    winning_pipeline_key: str | None = None  # set by evaluation_service after ranking