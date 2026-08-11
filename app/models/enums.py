"""
Shared status enums used across domain models.

Centralizing these in one file (rather than defining DocumentStatus inside
project.py and PipelineStatus inside experiment.py) avoids circular imports
later — e.g. if experiment.py ever needs to reference a document's status.
"""

from enum import Enum


class DocumentStatus(str, Enum):
    """Lifecycle state of an uploaded document."""
    UPLOADED = "uploaded"       # file saved, not yet processed
    PROCESSING = "processing"   # extraction/chunking/embedding in progress
    INDEXED = "indexed"         # present in the project's FAISS index
    FAILED = "failed"           # processing raised an error


class ProjectStatus(str, Enum):
    """Whether a project's index is ready to run experiments against."""
    EMPTY = "empty"        # no documents yet
    INDEXING = "indexing"  # at least one document currently processing
    READY = "ready"        # index built, experiments can run
    ERROR = "error"        # last indexing attempt failed


class PipelineResultStatus(str, Enum):
    """
    Outcome of a single pipeline's run within an experiment.

    This is the field our failure-isolation design decision depends on —
    when one pipeline fails, the experiment as a whole should still
    complete with this pipeline marked FAILED rather than aborting.
    """
    SUCCESS = "success"
    FAILED = "failed"


class ExperimentStatus(str, Enum):
    """
    Overall experiment status. Since we chose a SYNCHRONOUS /experiments/run
    endpoint, an experiment is only ever persisted after it's already
    finished — so in practice you'll mostly see COMPLETED or COMPLETED_WITH_ERRORS.
    RUNNING exists for completeness / future use if this ever becomes async.
    """
    RUNNING = "running"
    COMPLETED = "completed"                    # all pipelines succeeded
    COMPLETED_WITH_ERRORS = "completed_with_errors"  # at least one pipeline failed