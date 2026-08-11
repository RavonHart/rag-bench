"""
Wraps RAGAS to compute the two core metrics that are reliable WITHOUT a
ground-truth reference: faithfulness and answer relevancy.

Explicitly constructs and wraps an LLM client for RAGAS's own internal
judge calls, rather than relying on RAGAS's implicit env-var-based
auto-construction. Under concurrent load (multiple pipelines running via
asyncio.gather + asyncio.to_thread), that implicit path was observed to
intermittently fail with "self.llm is None" — the safer, deterministic
fix is to build the LLM wrapper once and pass it explicitly, with retry
configured, rather than depend on lazy internal init timing.
"""

from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, answer_relevancy

from app.core.config import settings
from app.core.exceptions import EvaluationError

# Built once at module import time, reused across every run_ragas() call —
# same "shared instance" pattern as llm/client.py's _client_instance and
# storage/faiss_store.py's faiss_store singleton.
# max_retries here is what actually fixes the APIConnectionError under
# concurrent load: RAGAS's own internal LLM calls will now retry
# transient connection failures instead of surfacing them as a hard
# metric failure.
_ragas_llm = LangchainLLMWrapper(
    ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        max_retries=3,
        timeout=60,
    )
)


def run_ragas(question: str, answer: str, contexts: list[str]) -> dict[str, float]:
    """
    Scores one (question, answer, retrieved_contexts) triple against the
    two RAGAS metrics that are reliable without ground truth.
    """
    dataset = Dataset.from_dict({
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
    })

    try:
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=_ragas_llm,  # explicit LLM, not RAGAS's implicit default
        )
    except Exception as e:
        raise EvaluationError(f"RAGAS evaluation failed: {e}") from e

    scores = result.to_pandas().iloc[0].to_dict()

    return {
        "faithfulness": scores.get("faithfulness"),
        "answer_relevancy": scores.get("answer_relevancy"),
    }