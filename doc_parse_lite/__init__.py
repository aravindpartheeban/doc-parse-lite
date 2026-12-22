"""doc-parse-lite SDK: CPU-first PDF/image document extraction."""
from .engine import PageResult, PaddleOCRStack, load_pages, page_count
from .markdown import document_markdown, page_markdown
from .paths import MODELS_ENV_VAR, inspect_models, resolve_models_dir

__version__ = "0.1.0"

__all__ = [
    "MODELS_ENV_VAR",
    "PageResult",
    "PaddleOCRStack",
    "__version__",
    "document_markdown",
    "inspect_models",
    "load_pages",
    "page_count",
    "page_markdown",
    "resolve_models_dir",
]
