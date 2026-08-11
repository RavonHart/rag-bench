"""
FastAPI routes for running and retrieving experiments.

POST /experiments/run is SYNCHRONOUS per our design decision — it awaits
the full orchestration (all pipelines + ranking) and returns the complete
Experiment in one response. No polling, no job IDs.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.exceptions import IndexNotFoundError, RAGBenchError
from app.models.experiment import Experiment, ExperimentRunRequest
from app.services.evaluation_services import rank_and_select_winner
from app.services.experiment_orchestrator import ExperimentOrchestrator
from app.storage.database import get_session
from app.storage.experiment_store import ExperimentStore

router = APIRouter(prefix="/experiments", tags=["experiments"])


def get_orchestrator() -> ExperimentOrchestrator:
    return ExperimentOrchestrator()


def get_experiment_store() -> ExperimentStore:
    return ExperimentStore()


@router.post("/run", response_model=Experiment, status_code=201)
async def run_experiment(
    request: ExperimentRunRequest,
    db: Session = Depends(get_session),
    orchestrator: ExperimentOrchestrator = Depends(get_orchestrator),
    store: ExperimentStore = Depends(get_experiment_store),
):
    """
    Runs every selected pipeline concurrently, ranks the results, persists
    the experiment, and returns it in full — one request/response cycle.

    Note this route is `async def` (not the sync `def` used in projects.py/
    documents.py) — required because it awaits orchestrator.run_experiment,
    which internally uses asyncio.gather(). FastAPI runs sync `def` routes
    in a thread pool automatically; async `def` routes run directly on the
    event loop, which is what lets our asyncio.gather() actually work as
    intended here.
    """
    try:
        experiment = await orchestrator.run_experiment(
            project_id=request.project_id,
            question=request.question,
            pipeline_keys=request.pipeline_keys,
            config_overrides=request.config,
        )
    except IndexNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))

    experiment = rank_and_select_winner(experiment)
    return store.save_experiment(db, experiment)


@router.get("/{experiment_id}", response_model=Experiment)
def get_experiment(
    experiment_id: str,
    db: Session = Depends(get_session),
    store: ExperimentStore = Depends(get_experiment_store),
):
    try:
        return store.get_experiment(db, experiment_id)
    except RAGBenchError:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")


@router.get("", response_model=list[Experiment])
def list_experiments(
    project_id: str,
    db: Session = Depends(get_session),
    store: ExperimentStore = Depends(get_experiment_store),
):
    """project_id is a required query param here (GET /experiments?project_id=...)
    rather than a path param — this endpoint isn't in the original API
    blueprint's exact shape, added as the natural way to list an project's
    experiment history for the dashboard."""
    return store.list_experiments_for_project(db, project_id)