"""
Centralized application settings, loaded from environment variables.

Using pydantic-settings means every config value is validated and typed
at startup (fail fast if something's missing/wrong) instead of failing
deep inside a service when a None sneaks through.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- LLM ---
    llm_provider: str = "openai"          # which client.py backend to use
    llm_model: str = "gpt-4o-mini"        # exactly ONE model per project rules
    llm_api_key: str = ""                 # set via .env, never hardcode

    # --- Embeddings ---
    embedding_model: str = "text-embedding-3-small"  # exactly ONE per project rules

    # --- Storage paths ---
    upload_dir: str = "uploads"
    index_dir: str = "indexes"
    sqlite_db_path: str = "ragbench.db"

    # --- Chunking defaults ---
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # --- Retrieval defaults ---
    top_k_retrieval: int = 10   # candidates retrieved before reranking
    top_k_final: int = 5        # candidates kept after cross-encoder rerank

    # --- LangSmith observability ---
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "ragbench"

    # tells pydantic-settings to read from a .env file automatically
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# Single shared instance — import this everywhere instead of
# instantiating Settings() again, so config is read from .env exactly once.
settings = Settings()

import os
os.environ.setdefault("OPENAI_API_KEY", settings.llm_api_key)