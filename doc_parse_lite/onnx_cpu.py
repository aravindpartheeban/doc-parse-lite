"""ONNX Runtime session factory supporting both CPU and DirectML (Windows GPU)."""
from __future__ import annotations

_DUPLICATE_NODE_ERR = "two nodes with same node name"


def available_providers() -> list[str]:
    """Return ONNX Runtime execution providers available in this environment."""
    import onnxruntime as ort

    return list(ort.get_available_providers())


def has_dml() -> bool:
    """True when `onnxruntime-directml` is installed and exposes DmlExecutionProvider."""
    return "DmlExecutionProvider" in available_providers()


def active_provider_label() -> str:
    """Short human-readable provider label for health/status reporting."""
    return "DirectML + CPU" if has_dml() else "CPU"


def make_session(path, threads: int = 0):
    """Create an ONNX Runtime session using DirectML when available, otherwise CPU.

    When running on DirectML:
    - disables memory pattern and forces sequential execution (required for dynamic shapes)
    - retries with ORT_ENABLE_BASIC if ORT_ENABLE_ALL triggers the known ORT-DML
      duplicate-node-name optimizer error (seen on PP-DocLayoutV4 in ORT 1.24.x).
    """
    import onnxruntime as ort

    use_dml = has_dml()
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if use_dml else ["CPUExecutionProvider"]
    levels = (
        (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
        if use_dml
        else (ort.GraphOptimizationLevel.ORT_ENABLE_ALL,)
    )
    last_exc: Exception | None = None
    for level in levels:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = level
        if use_dml:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if threads:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
        try:
            return ort.InferenceSession(str(path), so, providers=providers)
        except Exception as exc:
            last_exc = exc
            if _DUPLICATE_NODE_ERR not in str(exc):
                raise
    assert last_exc is not None
    raise last_exc
