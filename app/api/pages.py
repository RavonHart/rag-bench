"""
Routes that serve the Jinja2-rendered HTML pages themselves — as opposed
to api/projects.py, api/experiments.py etc., which serve JSON.

Kept on separate paths from the JSON API routes (/ instead of /projects)
specifically to avoid a routing collision: GET /projects already means
"list projects as JSON" in api/projects.py. projects.js calls that JSON
route via fetch() to populate the page after this route has rendered
the empty page shell.
"""

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory="templates")


@router.get("/")
def projects_page(request: Request):
    """The app's home page — project list + creation + document upload.
    projects.js populates it client-side via fetch('/projects')."""
    return templates.TemplateResponse("projects.html", {"request": request})


@router.get("/experiment")
def experiment_page(request: Request):
    """Experiment setup page — project_id arrives as a ?query= param,
    read client-side by experiment.js."""
    return templates.TemplateResponse("experiment.html", {"request": request})