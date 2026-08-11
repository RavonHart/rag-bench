"""
SQLAlchemy table definitions — the DATABASE shape.

Deliberately separate from app/models/ (the Pydantic domain shape).
These classes exist ONLY to define columns/relationships/types for
SQLite. Nothing outside storage/ should ever import from this file
directly — services and API routes only ever see Pydantic models,
converted at the boundary by project_store.py / experiment_store.py.
"""

import uuid
from datetime import datetime

from sqlalchemy import Column, String, DateTime, Integer, Float, ForeignKey, Text   
from sqlalchemy.orm import relationship

from app.storage.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class ProjectTable(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    description = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String, nullable=False, default="empty")
    total_chunk_count = Column(Integer, default=0)

    # one-to-many: a project has many documents. cascade="all, delete-orphan"
    # means deleting a project also deletes its document rows.
    documents = relationship("DocumentTable", back_populates="project", cascade="all, delete-orphan")
    experiments = relationship("ExperimentTable", back_populates="project", cascade="all, delete-orphan")


class DocumentTable(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    status = Column(String, nullable=False, default="uploaded")
    error_message = Column(String, nullable=True)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    page_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=True)

    project = relationship("ProjectTable", back_populates="documents")


class ExperimentTable(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True, default=_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    question = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String, nullable=False)
    winning_pipeline_key = Column(String, nullable=True)

    project = relationship("ProjectTable", back_populates="experiments")
    results = relationship("PipelineResultTable", back_populates="experiment", cascade="all, delete-orphan")


class PipelineResultTable(Base):
    """
    Stores one pipeline's result within an experiment.

    Note: retrieved_chunks, sources, and the RAGAS metrics are stored as
    JSON-serialized text (via Text columns), not normalized into separate
    tables. This is a deliberate simplicity trade-off — these fields are
    always read/written as a whole with their parent PipelineResult, never
    queried independently (e.g. we never need "find all results where
    faithfulness > 0.8" as a SQL query), so normalizing them would add
    join complexity for no real benefit at this scale.
    """
    __tablename__ = "pipeline_results"

    

    id = Column(String, primary_key=True, default=_uuid)
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False)
    pipeline_key = Column(String, nullable=False)
    status = Column(String, nullable=False)

    generated_answer = Column(Text, nullable=True)
    retrieved_chunks_json = Column(Text, nullable=True)   # JSON list[str]
    sources_json = Column(Text, nullable=True)             # JSON list[str]
    langsmith_trace_url = Column(String, nullable=True)

    error_type = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)

    # --- evaluation fields, flattened directly onto this table rather than
    # a separate EvaluationResultTable, since it's always 1:1 with a result ---
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    
    
    retrieval_latency_ms = Column(Float, nullable=True)
    generation_latency_ms = Column(Float, nullable=True)
    total_runtime_ms = Column(Float, nullable=True)
    token_usage = Column(Integer, nullable=True)
    retrieved_chunk_count = Column(Integer, nullable=True)
    compressed_chunk_count = Column(Integer, nullable=True)

    experiment = relationship("ExperimentTable", back_populates="results")