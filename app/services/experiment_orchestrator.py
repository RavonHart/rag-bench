"""
Runs selected pipelines concurrently via asyncio.gather(), isolates
per-pipeline failures, and assembles the final Experiment object.

This is where several earlier design decisions all converge:
- asyncio.gather() for orchestration (not Celery/background workers)
- failure isolation: one pipeline failing doesn't abort the others
- the orchestrator BUILDS the Experiment object; experiment_store.py only
  persists it (a boundary we deliberately kept clean in storage/)
"""

import asyncio
import time

from app.core.exceptions import PipelineExecutionError
from app.models.experiment import Experiment, PipelineResult, EvaluationResult
from app.models.enums import ExperimentStatus, PipelineResultStatus
from app.registry.pipeline_registry import get_pipeline


class ExperimentOrchestrator:
    async def run_experiment(
        self,
        project_id: str,
        question: str,
        pipeline_keys: list[str],
        config_overrides: dict | None = None,
    ) -> Experiment:
        """
        Runs every selected pipeline concurrently and returns a fully
        assembled Experiment — this is the synchronous entry point our
        earlier decision committed to: the caller (api/experiments.py)
        awaits this once and gets the complete result, no polling.
        """
        config_overrides = config_overrides or {}

        tasks = [
            self._run_single_pipeline(project_id, question, key, config_overrides)
            for key in pipeline_keys
        ]

        # return_exceptions=True is THE mechanism that makes failure
        # isolation work at this layer: without it, one task raising
        # would cancel every other in-flight task and propagate the
        # exception up, aborting the whole experiment. With it, a failed
        # task's exception is returned as a VALUE in the results list
        # instead of being raised — we handle it explicitly below.
        results = await asyncio.gather(*tasks, return_exceptions=True)

        pipeline_results: list[PipelineResult] = []
        for key, result in zip(pipeline_keys, results):
            if isinstance(result, Exception):
                # This branch is what "failure isolation" actually looks
                # like in code — an exception becomes a normal PipelineResult
                # with status=FAILED, not a crash that takes down the request.
                pipeline_results.append(
                    PipelineResult(
                        pipeline_key=key,
                        status=PipelineResultStatus.FAILED,
                        error_type=type(result).__name__,
                        error_message=str(result),
                    )
                )
            else:
                pipeline_results.append(result)

        overall_status = (
            ExperimentStatus.COMPLETED
            if all(r.status == PipelineResultStatus.SUCCESS for r in pipeline_results)
            else ExperimentStatus.COMPLETED_WITH_ERRORS
        )

        return Experiment(
            project_id=project_id,
            question=question,
            status=overall_status,
            results=pipeline_results,
            # winning_pipeline_key is intentionally left unset here —
            # ranking happens in evaluation_service.py, called separately
            # by api/experiments.py after this method returns. Keeping
            # orchestration (running pipelines) and ranking (comparing
            # results) as separate steps, not blended into one method.
        )

    async def _run_single_pipeline(
        self, project_id: str, question: str, pipeline_key: str, config_overrides: dict
    ) -> PipelineResult:
        """
        Runs ONE pipeline and returns a PipelineResult. Raises on failure
        (rather than catching internally) — the caller's asyncio.gather
        with return_exceptions=True is what catches it. Keeping the
        try/except at the gather() call site rather than here means
        there's exactly ONE place failure-to-PipelineResult conversion
        happens, not duplicated per-pipeline logic.
        """
        registered = get_pipeline(pipeline_key)
        spec = registered.spec
        graph = registered.graph

        merged_config = spec.default_config.model_dump()
        merged_config.update(config_overrides)

        initial_state = {
            "project_id": project_id,
            "query": question,
            "top_k_retrieval": merged_config["top_k_retrieval"],
            "top_k_final": merged_config["top_k_final"],
            "num_sub_queries": merged_config["num_sub_queries"],
        }

        # CPU-bound stages inside these graphs (FAISS search, cross-encoder
        # inference) would block the event loop if awaited directly inside
        # an async graph node. LangGraph's .ainvoke() exists for async
        # graphs, but our node functions (retrieval_node, generation_node,
        # etc.) are plain SYNC functions — this is a deliberate V1
        # simplicity choice. Running the whole graph.invoke() call inside
        # asyncio.to_thread() here means the CPU-bound work happens off
        # the event loop, letting other pipelines' LLM/RAGAS I/O calls
        # actually overlap concurrently, without needing every individual
        # node function to be rewritten as async.
        start = time.time()
        try:
            final_state = await asyncio.to_thread(graph.invoke, initial_state)
        except Exception as e:
            raise PipelineExecutionError(pipeline_key, str(e)) from e
        total_runtime_ms = (time.time() - start) * 1000

        if final_state.get("error"):
            raise PipelineExecutionError(pipeline_key, final_state["error"])

        return self._build_success_result(pipeline_key, final_state, total_runtime_ms)

    def _build_success_result(self, pipeline_key: str, state: dict, total_runtime_ms: float) -> PipelineResult:
        """Converts a successful graph's final state into a PipelineResult."""
        chunks = state.get("reranked_chunks") or state.get("compressed_chunks") or state.get("retrieved_chunks") or []

        evaluation = None
        eval_scores = state.get("evaluation_scores")
        if eval_scores:
            evaluation = EvaluationResult(
                faithfulness=eval_scores.get("faithfulness"),
                answer_relevancy=eval_scores.get("answer_relevancy"),
                context_precision=eval_scores.get("context_precision"),
                retrieval_latency_ms=state.get("retrieval_latency_ms"),
                generation_latency_ms=state.get("generation_latency_ms"),
                total_runtime_ms=total_runtime_ms,
                token_usage=state.get("token_usage"),
                retrieved_chunk_count=len(state.get("retrieved_chunks") or []),
                compressed_chunk_count=len(state["compressed_chunks"]) if state.get("compressed_chunks") else None,
            )

        return PipelineResult(
            pipeline_key=pipeline_key,
            status=PipelineResultStatus.SUCCESS,
            generated_answer=state.get("generated_answer"),
            retrieved_chunks=[c[0] for c in chunks],
            sources=list({c[1] for c in chunks}),  # dedupe source filenames
            evaluation=evaluation,
        )