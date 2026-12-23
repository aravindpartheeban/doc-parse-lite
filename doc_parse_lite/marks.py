"""Strikeout and underline restoration for born-digital PDFs using vendored shrike (Apache-2.0)."""
from pathlib import Path

from .engine import PDFIUM_LOCK


def mark_markdown(source_path, markdown: str, pages=None) -> str:
    """Annotate `~~strike~~` / `<u>underline</u>` marks from vector PDF geometry.

    Args:
        source_path: Path to the source document. Non-PDF files are returned unchanged.
        markdown: Rendered Markdown string to annotate.
        pages: Optional 1-based page numbers included in `markdown` (defaults to all pages).

    Uses shrike's `mode="text"` so no external Tesseract binary is needed, and
    holds `engine.PDFIUM_LOCK` because PDFium is not thread-safe.
    """
    if not markdown or not source_path:
        return markdown
    path = Path(source_path)
    if path.suffix.lower() != ".pdf" or not path.is_file():
        return markdown
    try:
        from ._shrike import detect, mark_markdown as _shrike_mark_md

        page_indices = [p - 1 for p in pages] if pages else None
        with PDFIUM_LOCK:
            spans = detect(str(path), pages=page_indices, mode="text")
        if not spans:
            return markdown
        return _shrike_mark_md(markdown, spans)
    except Exception:
        return markdown
