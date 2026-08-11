"""
Custom exception hierarchy for RAGBench.

Why custom exceptions instead of raising generic Exception/ValueError:
1. Callers can catch specific failure types (e.g. catch only
   PipelineExecutionError during experiment orchestration, let a
   ProjectNotFoundError bubble up as a 404 in the API layer).
2. It documents, in code, what can actually go wrong in this system —
   readable as a list of "known failure modes."
"""


class RAGBenchError(Exception):
    """Base class for all custom exceptions in this app. Never raised directly."""
    pass


# --- Project / Document errors ---

class ProjectNotFoundError(RAGBenchError):
    """Raised when a project_id doesn't exist in the store."""
    pass


class DocumentNotFoundError(RAGBenchError):
    """Raised when a document_id doesn't exist in the store."""
    pass


class DocumentProcessingError(RAGBenchError):
    """Raised when PDF extraction, chunking, or embedding fails for a document."""
    pass


# --- Indexing / Storage errors ---

class IndexNotFoundError(RAGBenchError):
    """Raised when a project's FAISS index hasn't been built yet, but an
    operation (e.g. running an experiment) requires it."""
    pass


class IndexBuildError(RAGBenchError):
    """Raised when FAISS index construction fails."""
    pass


# --- Pipeline / Experiment errors ---

class PipelineNotFoundError(RAGBenchError):
    """Raised when a requested pipeline name isn't in the registry."""
    pass


class PipelineExecutionError(RAGBenchError):
    """
    Raised when a single retrieval pipeline fails during an experiment
    (timeout, API error, OOM, etc).

    This is caught by experiment_orchestrator.py and converted into a
    PipelineResult with status=FAILED — it should NOT abort the whole
    experiment. See our failure-isolation design decision.
    """
    def __init__(self, pipeline_name: str, message: str):
        self.pipeline_name = pipeline_name
        super().__init__(f"Pipeline '{pipeline_name}' failed: {message}")


class EvaluationError(RAGBenchError):
    """Raised when RAGAS scoring fails for a pipeline result."""
    pass