"""
FastAPI routes serving Jinja2-rendered dashboard pages.

Unlike every other api/ file so far (which return JSON), these routes
return HTML via Jinja2Templates — this is the one place in the API layer
that's coupled to the server-rendered frontend rather than being a pure
JSON API. Kept as its own router file specifically so this coupling
doesn't bleed into projects.py/experiments.py, which stay pure JSON APIs
usable independently of the templates.
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.core.exceptions import RAGBenchError
from app.services.dashboard_services import build_summary, build_comparison_table, build_chart_data
from app.storage.database import get_session
from app.storage.experiment_store import ExperimentStore

router = APIRouter(tags=["dashboard"])
templates = Jinja2Templates(directory="templates")


@router.get("/dashboard/{experiment_id}")
def view_dashboard(
    experiment_id: str,
    request: Request,
    db: Session = Depends(get_session),
):
    """
    Renders the full dashboard page for one experiment: summary, comparison
    table, and chart data — all pre-computed here and passed into the
    template context, so dashboard.html stays a pure rendering template
    with no business logic of its own (same "logic stays out of the
    presentation layer" principle CLAUDE.md applies to API routes).
    """
    store = ExperimentStore()
    try:
        experiment = store.get_experiment(db, experiment_id)
    except RAGBenchError:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,  # Jinja2Templates requires "request" in context — FastAPI/Starlette convention
            "summary": build_summary(experiment),
            "comparison_rows": build_comparison_table(experiment),
            "chart_data": build_chart_data(experiment),
        },
    )