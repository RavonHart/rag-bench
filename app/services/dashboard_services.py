"""
Aggregates experiment data into the shapes the dashboard needs to render:
summary info, the comparison table, and chart-ready data series.

This service does NO new computation on scores — faithfulness/relevancy/
precision/latency/tokens already exist on each PipelineResult by the time
an Experiment reaches here. This layer only RESHAPES existing data for
display, it doesn't recompute anything evaluation_service.py already did.
"""

from app.models.experiment import Experiment
from app.models.enums import PipelineResultStatus


class ExperimentSummary:
    """Plain data container for the dashboard's top summary section —
    not a Pydantic model since this is UI-shaping, not a domain concept
    that needs validation or persistence."""

    def __init__(self, experiment: Experiment):
        self.project_id = experiment.project_id
        self.question = experiment.question
        self.status = experiment.status
        self.winning_pipeline_key = experiment.winning_pipeline_key
        self.pipeline_count = len(experiment.results)
        self.failed_count = sum(1 for r in experiment.results if r.status == PipelineResultStatus.FAILED)


class ComparisonRow:
    """One row of the dashboard's comparison table — one per pipeline.
    Now also carries the detail-view fields (answer, chunks, sources,
    trace link) needed for the expandable Pipeline Details section."""

    def __init__(
        self,
        pipeline_key: str,
        status: PipelineResultStatus,
        evaluation,
        error_message: str | None,
        generated_answer: str | None,
        retrieved_chunks: list[str] | None,
        sources: list[str] | None,
        langsmith_trace_url: str | None,
    ):
        self.pipeline_key = pipeline_key
        self.status = status
        self.error_message = error_message

        self.faithfulness = evaluation.faithfulness if evaluation else None
        self.answer_relevancy = evaluation.answer_relevancy if evaluation else None
        
        self.total_runtime_ms = evaluation.total_runtime_ms if evaluation else None
        self.token_usage = evaluation.token_usage if evaluation else None
        self.retrieved_chunk_count = evaluation.retrieved_chunk_count if evaluation else None
        self.compressed_chunk_count = evaluation.compressed_chunk_count if evaluation else None

        # --- detail-view fields, only meaningful when status == SUCCESS ---
        self.generated_answer = generated_answer
        self.retrieved_chunks = retrieved_chunks or []
        self.sources = sources or []
        self.langsmith_trace_url = langsmith_trace_url


def build_summary(experiment: Experiment) -> ExperimentSummary:
    return ExperimentSummary(experiment)


def build_comparison_table(experiment: Experiment) -> list[ComparisonRow]:
    """
    Returns one row per pipeline, SUCCESSFUL and FAILED alike — this is
    the dashboard-layer expression of failure isolation: a failed pipeline
    still gets a row (showing its error), it's just not excluded from
    the table entirely. Rows are sorted with the winning pipeline first,
    then remaining successes by faithfulness descending, then failures last.
    """
    def sort_key(result):
        if result.pipeline_key == experiment.winning_pipeline_key:
            return (0, 0)
        if result.status == PipelineResultStatus.FAILED:
            return (2, 0)
        faithfulness = result.evaluation.faithfulness if result.evaluation and result.evaluation.faithfulness else 0
        return (1, -faithfulness)

    sorted_results = sorted(experiment.results, key=sort_key)

    return [
        ComparisonRow(
            pipeline_key=r.pipeline_key,
            status=r.status,
            evaluation=r.evaluation,
            error_message=r.error_message,
            generated_answer=r.generated_answer,
            retrieved_chunks=r.retrieved_chunks,
            sources=r.sources,
            langsmith_trace_url=r.langsmith_trace_url,
        )
        for r in sorted_results
        ]


def build_chart_data(experiment: Experiment) -> dict[str, dict]:
    """
    Returns data pre-shaped for Chart.js — one entry per metric, each
    containing parallel `labels` (pipeline keys) and `values` arrays.
    Only SUCCESSFUL pipelines are included in chart data — a null/missing
    value plotted on a bar chart is confusing, whereas the comparison
    table (above) can show a failed row with an explicit error message
    instead. This is a deliberate difference in how the two dashboard
    sections handle failures.
    """
    successful = [r for r in experiment.results if r.status == PipelineResultStatus.SUCCESS and r.evaluation]

    def series_for(metric_getter) -> dict:
        return {
            "labels": [r.pipeline_key for r in successful],
            "values": [metric_getter(r.evaluation) for r in successful],
        }

    return {
        "faithfulness": series_for(lambda e: e.faithfulness),
        "answer_relevancy": series_for(lambda e: e.answer_relevancy),
        
        "latency_ms": series_for(lambda e: e.total_runtime_ms),
        "token_usage": series_for(lambda e: e.token_usage),
    }