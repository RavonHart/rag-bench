"""
Thin wrapper around the LLM provider SDK — the ONE place provider-specific
code lives. Everything else (generator.py, retrieval/multi_query.py,
retrieval/compression.py) calls client.complete(prompt) and never touches
OpenAI/Anthropic/etc. directly.

Frozen design constraint: exactly ONE generation model, no comparisons —
this file is where that constraint is enforced in code, same pattern as
embedder.py enforcing the single-embedding-model constraint.
"""

from openai import OpenAI

from app.core.config import settings
from app.core.exceptions import RAGBenchError


class LLMClient:
    def __init__(self):
        self._client = OpenAI(api_key=settings.llm_api_key)
        self._model = settings.llm_model

    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        """
        Sends a single prompt, returns the text response.

        Deliberately simple signature (just prompt in, text out) — no
        exposed temperature/system-prompt/multi-turn parameters, because
        nothing in this app currently needs them. Every call site (query
        expansion, compression, final answer generation) is a single-shot
        "here's context, give me text back" call. Add parameters only
        when an actual caller needs them, not speculatively.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
        except Exception as e:
            raise RAGBenchError(f"LLM request failed: {e}") from e

        return response.choices[0].message.content or ""

    def complete_with_usage(self, prompt: str, max_tokens: int = 1000) -> tuple[str, int]:
        """
        Same as complete(), but also returns token usage — needed
        specifically by generator.py's final answer step, since
        PipelineResult.evaluation.token_usage needs a real number.
        Kept as a separate method rather than always returning usage from
        complete(), so every other call site (expansion, compression)
        that doesn't care about usage keeps a simple `text = client.complete(...)`
        call instead of unpacking a tuple it doesn't need.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
        except Exception as e:
            raise RAGBenchError(f"LLM request failed: {e}") from e

        text = response.choices[0].message.content or ""
        total_tokens = response.usage.total_tokens if response.usage else 0
        return text, total_tokens


# Single shared instance, same pattern as faiss_store — avoids
# re-instantiating an OpenAI client (and re-reading the API key) on
# every single call site across the app.
_client_instance = LLMClient()


def get_llm_client() -> LLMClient:
    return _client_instance

_client_instance = LLMClient()