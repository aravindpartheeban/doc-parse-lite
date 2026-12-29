"""Strikeout and underline restoration using vendored shrike (Apache-2.0).

Uses vector PDF geometry on born-digital pages and reuses doc-parse-lite's own
PaddleOCR line boxes on scanned pages/images (no external Tesseract binary needed).
"""
import logging
from pathlib import Path

from .engine import PDFIUM_LOCK

logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
DEFAULT_IMAGE_DPI = 200.0


def _image_dpi(source_path: Path, page_index: int = 0) -> float:
    """Match shrike's `as_pdf` DPI logic so pixel boxes map identically to PDF points."""
    try:
        from PIL import Image

        with Image.open(source_path) as im:
            if page_index > 0 and getattr(im, "n_frames", 1) > page_index:
                im.seek(page_index)
            dpi = float((im.info.get("dpi") or (DEFAULT_IMAGE_DPI,))[0] or DEFAULT_IMAGE_DPI)
            return DEFAULT_IMAGE_DPI if dpi < 30 else dpi
    except Exception:
        return DEFAULT_IMAGE_DPI


def ocr_items_for_page(ocr_lines, source_path=None, zoom: float = 2.0, page: int = 1) -> list[dict]:
    """Convert `PageResult.ocr_lines` (page pixels) into shrike items (top-left PDF points)."""
    if not ocr_lines:
        return []
    path = Path(source_path) if source_path else None
    if path is not None and path.suffix.lower() in IMAGE_SUFFIXES:
        scale = 72.0 / _image_dpi(path, page_index=max(0, page - 1))
    else:
        scale = 1.0 / (zoom if zoom and zoom > 0 else 2.0)
    items = []
    for ln in ocr_lines:
        text = (ln.get("text") or "").strip()
        bbox = ln.get("bbox")
        if not text or not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (float(v) * scale for v in bbox)
        items.append({
            "text": text,
            "x0": min(x0, x1),
            "y0": min(y0, y1),
            "x1": max(x0, x1),
            "y1": max(y0, y1),
        })
    return items


def mark_markdown(
    source_path,
    markdown: str,
    pages=None,
    ocr_words: dict[int, list[dict]] | None = None,
    mode: str | None = None,
) -> str:
    """Annotate `~~strike~~` / `<u>underline</u>` marks on PDFs or images.

    Args:
        source_path: Path to the source document.
        markdown: Rendered Markdown string to annotate.
        pages: Optional 1-based page numbers included in `markdown` (defaults to all pages).
        ocr_words: Optional `{1-based page: [shrike items]}` from PaddleOCRStack (see
            `ocr_items_for_page`). When supplied, scanned regions/pages use these boxes
            instead of Tesseract. Pages without entries default to `[]` so Tesseract is
            never invoked.
        mode: Optional shrike mode (`"text"`, `"auto"`, `"image"`). Defaults to `"text"`
            when `ocr_words` is None and `"auto"` when `ocr_words` is provided.
    """
    if not markdown or not source_path:
        return markdown
    path = Path(source_path)
    suffix = path.suffix.lower()
    if not path.is_file():
        return markdown
    is_pdf = suffix == ".pdf"
    is_image = suffix in IMAGE_SUFFIXES
    if not is_pdf and not is_image:
        return markdown
    if is_image and not ocr_words:
        return markdown
    try:
        from ._shrike import detect, mark_markdown as _shrike_mark_md

        page_indices = [p - 1 for p in pages] if pages else None
        if ocr_words is None:
            run_mode = mode or "text"
            shrike_words = None
        else:
            run_mode = mode or ("image" if is_image else "auto")
            shrike_words = {int(p) - 1: (items or []) for p, items in ocr_words.items()}
            if page_indices is not None:
                for idx in page_indices:
                    shrike_words.setdefault(idx, [])
            else:
                class _NoTesseractWords(dict):
                    def get(self, key, default=None):
                        return super().get(key, [] if default is None else default)

                shrike_words = _NoTesseractWords(shrike_words)

        with PDFIUM_LOCK:
            spans = detect(str(path), pages=page_indices, mode=run_mode, words=shrike_words)
        if not spans:
            return markdown
        return _shrike_mark_md(markdown, spans)
    except Exception as exc:
        logger.warning("shrike mark restoration failed for %s: %s", path.name, exc)
        return markdown
