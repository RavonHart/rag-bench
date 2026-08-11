"""
FastAPI application entrypoint — instantiates the app, mounts static
files, and registers every router.

This file should stay this thin. No business logic, no route handlers
defined directly here — everything routes to api/*.py, everything else
routes to services/*.py. If this file starts growing beyond
app-wiring/startup concerns, that's a sign logic is leaking into the
wrong layer.
"""
from app.core import tracing
from app.api import projects, documents, pipelines, experiments, dashboard, pages
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import projects, documents, pipelines, experiments, dashboard
from app.storage.database import init_db

app = FastAPI(
    title="RAGBench",
    description="A RAG retrieval strategy experimentation platform.",
)

# Serves everything under static/ (CSS, JS, images) at /static/*.
# Referenced in templates as e.g. <link href="/static/css/base.css">.
app.mount("/static", StaticFiles(directory="static"), name="static")

# Every router built across api/*.py, registered here in one place.
# Prefixes (e.g. /projects, /experiments) are already set on each router
# itself (see api/projects.py's APIRouter(prefix="/projects", ...)) —
# main.py doesn't add prefixes, just mounts what each router declares.
app.include_router(projects.router)
app.include_router(documents.router)
app.include_router(pipelines.router)
app.include_router(experiments.router)
app.include_router(dashboard.router)
app.include_router(pages.router)

@app.on_event("startup")
def on_startup():
    """
    Creates SQLite tables if they don't exist yet — safe to call on every
    startup since Base.metadata.create_all() is a no-op for tables that
    already exist. This is also implicitly where the pipeline registry
    gets loaded: importing app.api.experiments above transitively imports
    registry/pipeline_registry.py, which compiles all 7 LangGraph graphs
    and loads the cross-encoder model at IMPORT time, not here — so by
    the time this function runs, that work is already done.
    """
    init_db()


