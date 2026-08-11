"""
Persistence layer for Experiment and PipelineResult.

Same boundary pattern as project_store.py: callers only ever see Pydantic
models (Experiment, PipelineResult, EvaluationResult), never SQLAlchemy
table objects.
"""

import json
from sqlalchemy.orm import Session

from app.core.exceptions import RAGBenchError
from app.models.experiment import Experiment, PipelineResult, EvaluationResult
from app.models.enums import ExperimentStatus, PipelineResultStatus
from app.storage.db_models import ExperimentTable, PipelineResultTable


def _to_pipeline_result(row: PipelineResultTable) -> PipelineResult:
    """Convert a SQLAlchemy PipelineResultTable row into a Pydantic PipelineResult."""
    evaluation = None
    # Only build an EvaluationResult if the pipeline actually succeeded —
    # a FAILED result has no evaluation data, all these fields are None.
    if row.status == PipelineResultStatus.SUCCESS.value:
        evaluation = EvaluationResult(
            faithfulness=row.faithfulness,
            answer_relevancy=row.answer_relevancy,
            
            
            retrieval_latency_ms=row.retrieval_latency_ms,
            generation_latency_ms=row.generation_latency_ms,
            total_runtime_ms=row.total_runtime_ms,
            token_usage=row.token_usage,
            retrieved_chunk_count=row.retrieved_chunk_count,
            compressed_chunk_count=row.compressed_chunk_count,
        )

    return PipelineResult(
        pipeline_key=row.pipeline_key,
        status=PipelineResultStatus(row.status),
        generated_answer=row.generated_answer,
        retrieved_chunks=json.loads(row.retrieved_chunks_json) if row.retrieved_chunks_json else None,
        sources=json.loads(row.sources_json) if row.sources_json else None,
        evaluation=evaluation,
        langsmith_trace_url=row.langsmith_trace_url,
        error_type=row.error_type,
        error_message=row.error_message,
    )


def _to_experiment(row: ExperimentTable) -> Experiment:
    return Experiment(
        id=row.id,
        project_id=row.project_id,
        question=row.question,
        created_at=row.created_at,
        status=ExperimentStatus(row.status),
        results=[_to_pipeline_result(r) for r in row.results],
        winning_pipeline_key=row.winning_pipeline_key,
    )


class ExperimentStore:
    """
    Pure save/load for experiments — no assembly logic here.

    Per our design decision: experiment_orchestrator.py is responsible for
    BUILDING a complete Experiment object (running pipelines, collecting
    results, computing status). This class only persists and retrieves
    what it's given — it never runs a pipeline or computes a status itself.
    """

    def save_experiment(self, db: Session, experiment: Experiment) -> Experiment:
        """
        Saves a fully-assembled Experiment (called once, after the
        orchestrator has finished running all pipelines — the endpoint
        is synchronous, so there's never a "partial" experiment to save).
        """
        exp_row = ExperimentTable(
            id=experiment.id,
            project_id=experiment.project_id,
            question=experiment.question,
            status=experiment.status.value,
            winning_pipeline_key=experiment.winning_pipeline_key,
        )
        db.add(exp_row)

        for result in experiment.results:
            eval_fields = {}
            if result.evaluation is not None:
                eval_fields = result.evaluation.model_dump()

            result_row = PipelineResultTable(
                experiment_id=experiment.id,
                pipeline_key=result.pipeline_key,
                status=result.status.value,
                generated_answer=result.generated_answer,
                retrieved_chunks_json=json.dumps(result.retrieved_chunks) if result.retrieved_chunks else None,
                sources_json=json.dumps(result.sources) if result.sources else None,
                langsmith_trace_url=result.langsmith_trace_url,
                error_type=result.error_type,
                error_message=result.error_message,
                **eval_fields,  # unpacks faithfulness, answer_relevancy, etc. directly
            )
            db.add(result_row)

        db.commit()
        db.refresh(exp_row)
        return _to_experiment(exp_row)

    def get_experiment(self, db: Session, experiment_id: str) -> Experiment:
        row = db.query(ExperimentTable).filter(ExperimentTable.id == experiment_id).first()
        if row is None:
            raise RAGBenchError(f"Experiment {experiment_id} not found")
        return _to_experiment(row)

    def list_experiments_for_project(self, db: Session, project_id: str) -> list[Experiment]:
        rows = (
            db.query(ExperimentTable)
            .filter(ExperimentTable.project_id == project_id)
            .order_by(ExperimentTable.created_at.desc())
            .all()
        )
        return [_to_experiment(row) for row in rows]