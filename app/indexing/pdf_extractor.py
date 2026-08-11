"""
PDF text extraction using PyMuPDF (imported as `fitz`, its internal module name).

This file has exactly one job: given a file path, return the raw text
content and page count. It does NOT chunk, embed, or know anything about
FAISS — those are chunker.py and embedder.py's jobs, kept separate so each
step can fail and be tested independently.
"""

import fitz  # PyMuPDF's import name — package installs as "pymupdf", imports as "fitz"

from app.core.exceptions import DocumentProcessingError


class ExtractedDocument:
    """Simple container for what extraction produces — not a Pydantic
    model since this is an internal intermediate value, never serialized
    over the API or stored directly in the DB."""

    def __init__(self, text: str, page_count: int):
        self.text = text
        self.page_count = page_count


def extract_text(file_path: str) -> ExtractedDocument:
    """
    Extracts all text from a PDF, page by page, joined with double
    newlines to preserve rough page boundaries (helps the chunker avoid
    merging unrelated content from adjacent pages into one chunk).

    Raises DocumentProcessingError on any failure (corrupt file, encrypted
    PDF without password, etc.) rather than letting a raw PyMuPDF exception
    propagate — callers (indexing_service) should only need to catch our
    own exception types, not know PyMuPDF's internals.
    """
    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise DocumentProcessingError(f"Failed to open PDF at {file_path}: {e}") from e

    try:
        page_texts = []
        for page in doc:
            page_texts.append(page.get_text())
        full_text = "\n\n".join(page_texts)
        page_count = doc.page_count
    except Exception as e:
        raise DocumentProcessingError(f"Failed to extract text from {file_path}: {e}") from e
    finally:
        doc.close()  # always release the file handle, even if extraction failed partway

    if not full_text.strip():
        # An empty result usually means a scanned/image-only PDF with no
        # OCR layer — worth a specific error rather than silently indexing
        # zero chunks and confusing the user later.
        raise DocumentProcessingError(
            f"No extractable text found in {file_path}. "
            "This may be a scanned/image-only PDF (OCR is out of scope for V1)."
        )

    return ExtractedDocument(text=full_text, page_count=page_count)