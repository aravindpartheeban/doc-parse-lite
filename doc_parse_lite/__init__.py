"""doc-parse-lite SDK: CPU/DirectML PDF/image document extraction."""
from .engine import PageResult, PaddleOCRStack, load_pages, page_count
from .markdown import document_markdown, page_markdown
from .marks import mark_markdown, ocr_items_for_page
from .onnx_cpu import active_provider_label, has_dml
from .paths import MODELS_ENV_VAR, bundled_models_dir, inspect_models, resolve_models_dir

__version__ = "0.3.0"

__all__ = [
    "MODELS_ENV_VAR",
    "PageResult",
    "PaddleOCRStack",
    "__version__",
    "active_provider_label",
    "bundled_models_dir",
    "document_markdown",
    "has_dml",
    "inspect_models",
    "load_pages",
    "mark_markdown",
    "ocr_items_for_page",
    "page_count",
    "page_markdown",
    "resolve_models_dir",
]
