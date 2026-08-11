"""
FastAPI route for listing available pipelines — read-only, no service
layer needed since this is a direct passthrough to the registry (a static,
in-memory structure, not something requiring DB access or business logic).
"""

from fastapi import APIRouter

from app.models.pipeline import PipelineSpec
from app.registry.pipeline_registry import list_pipeline_specs

router = APIRouter(prefix="/pipelines", tags=["pipelines"])


@router.get("", response_model=list[PipelineSpec])
def get_pipelines():
    """
    Returns metadata for all 7 registered pipelines — this is what the
    frontend's pipeline selection UI reads to render checkboxes/cards for
    each strategy, without hardcoding pipeline names in JavaScript.
    """
    return list_pipeline_specs()