"""
Ranks pipeline results within a completed experiment and determines the
winning pipeline.

Deliberately separate from experiment_orchestrator.py: the orchestrator's
job is RUNNING pipelines and collecting raw results; this service's job
is COMPARING results that already exist. Keeping ranking logic here means
the ranking algorithm can change without touching orchestration code at all.
"""

from app.models.experiment import Experiment
from app.models.enums import PipelineResultStatus


def rank_and_select_winner(experiment: Experiment) -> Experiment:
    """
    Computes a composite score for each SUCCESSFUL pipeline result and
    sets experiment.winning_pipeline_key to the highest scorer.

    Failed pipelines are excluded from ranking entirely — there's nothing
    to score. If EVERY pipeline failed, winning_pipeline_key stays None.

    Composite score: unweighted average of the three RAGAS metrics.
    This is a simple, defensible default — not a claim that all three
    metrics matter equally in every use case. A more sophisticated
    version might let the user weight faithfulness higher than relevancy,
    but that's speculative complexity for a V1 with no user demand for it.
    """
    successful = [r for r in experiment.results if r.status == PipelineResultStatus.SUCCESS and r.evaluation]

    if not successful:
        return experiment

    def composite_score(result) -> float:
        eval_ = result.evaluation
        scores = [s for s in (eval_.faithfulness, eval_.answer_relevancy) if s is not None]
        return sum(scores) / len(scores) if scores else 0.0

    winner = max(successful, key=composite_score)
    experiment.winning_pipeline_key = winner.pipeline_key
    return experiment