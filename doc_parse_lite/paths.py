"""Model directory resolution and availability checks for doc-parse-lite."""
import os
from pathlib import Path

MODELS_ENV_VAR = "DOC_PARSE_LITE_MODELS_DIR"


def bundled_models_dir() -> Path:
    """Default location of models bundled inside the installed package."""
    return Path(__file__).resolve().parent / "models"


def resolve_models_dir(explicit=None) -> Path:
    """Resolve the model root directory.

    Precedence:
    1. Explicit `explicit` argument
    2. `DOC_PARSE_LITE_MODELS_DIR` environment variable
    3. Models bundled inside the package (`doc_parse_lite/models`)
    4. Repo-local `<pkg>/../models`, `<pkg>/../../models`, or `<cwd>/models` when present
    """
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    env_val = os.environ.get(MODELS_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    pkg_dir = Path(__file__).resolve().parent
    candidates = (
        bundled_models_dir(),
        pkg_dir.parent / "models",
        pkg_dir.parent.parent / "models",
        Path.cwd() / "models",
    )
    for candidate in candidates:
        if (candidate / "paddle").is_dir():
            return candidate.resolve()
    return bundled_models_dir()


def inspect_models(models_dir=None) -> dict:
    """Report resolved model directory and availability of expected artifacts."""
    root = resolve_models_dir(models_dir)
    expected = {
        "layout_onnx": root / "paddle" / "layout" / "inference.onnx",
        "layout_yml": root / "paddle" / "layout" / "inference.yml",
        "det_onnx": root / "paddle" / "det" / "inference.onnx",
        "det_yml": root / "paddle" / "det" / "inference.yml",
        "rec_onnx": root / "paddle" / "rec" / "inference.onnx",
        "rec_yml": root / "paddle" / "rec" / "inference.yml",
        "lynx_eyes": root / "lynxtsr" / "eyes_splitter.onnx",
        "lynx_head": root / "lynxtsr" / "head.onnx",
        "chart_classifier": root / "chart-type-class" / "model.onnx",
    }
    return {
        "models_dir": str(root),
        "env_var": MODELS_ENV_VAR,
        "files": {name: {"path": str(path), "exists": path.is_file()} for name, path in expected.items()},
    }
