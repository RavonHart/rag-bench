"""
BM25 (lexical/keyword) retrieval — the classic sparse retrieval baseline.

Unlike dense retrieval, BM25 has no notion of semantic similarity — it
scores documents by term frequency, weighted to penalize very common
words and reward exact keyword matches. Complementary to dense retrieval:
strong on exact terms/acronyms/codes dense embeddings can blur together,
weak on paraphrased or conceptually-related-but-differently-worded text.

Design note: BM25 needs the FULL chunk corpus tokenized and re-indexed
into a BM25Okapi object EVERY call, because rank_bm25 has no built-in
persistence — unlike FAISS, there's no "save/load index" here. This is a
real performance cost (rebuilding the BM25 index from scratch per
retrieval call) that's acceptable at V1 scale but worth naming plainly.
"""

from rank_bm25 import BM25Okapi

from app.storage.faiss_store import faiss_store


def _tokenize(text: str) -> list[str]:
    """
    Minimal whitespace + lowercase tokenizer. BM25 doesn't need anything
    fancier (stemming, stopword removal) to work reasonably — those are
    optimizations, not correctness requirements, and add complexity
    without changing which strategy wins the retrieval comparison.
    """
    return text.lower().split()


def bm25_retrieve(project_id: str, query: str, top_k: int) -> list[tuple[str, str, float]]:
    """
    Returns the top_k chunks by BM25 score, same (chunk_text, source,
    score) tuple shape as dense_retrieve — EXCEPT here higher score =
    more relevant (opposite direction from FAISS's distance). Callers
    that combine both (hybrid.py) must account for this inversion.
    """
    _, chunks, sources = faiss_store.load_index(project_id)

    tokenized_corpus = [_tokenize(chunk) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Pair each chunk with its score, sort descending, take top_k.
    scored = list(zip(chunks, sources, scores))
    scored.sort(key=lambda x: x[2], reverse=True)

    return scored[:top_k]