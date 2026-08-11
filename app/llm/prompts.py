"""
Centralized prompt templates for generation.

Kept separate from generator.py so the prompt WORDING can be reviewed/
tuned independently of the CODE that fills it in and calls the LLM —
useful when you're iterating on prompt quality without touching logic.
"""

ANSWER_GENERATION_PROMPT = """Answer the question using ONLY the information in the context below. \
If the context doesn't contain enough information to answer, say so explicitly rather than guessing.

Context:
{context}

Question: {question}

Answer:"""