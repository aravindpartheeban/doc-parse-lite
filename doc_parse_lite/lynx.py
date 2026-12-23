"""Upstream LynxTSR table-structure integration (CPU and DirectML compatible)."""
import threading
from pathlib import Path

from .onnx_cpu import has_dml, make_session

_PATCH_LOCK = threading.Lock()


class LynxTableStructure:
    """Batched reader around the upstream ONNX Runtime implementation.

    When `onnxruntime-directml` is installed, routes LynxTSR's two FP32 sessions
    through `onnx_cpu.make_session` so they run on `DmlExecutionProvider` while
    preserving upstream weight SHA-256 verification. On CPU `onnxruntime`,
    upstream `TableReader(..., device='cpu')` runs unchanged.
    """

    def __init__(self, model_dir, threads=0):
        from lynxtsr import TableReader
        import lynxtsr.reader as lynx_reader

        if has_dml():
            with _PATCH_LOCK:
                orig_session = lynx_reader._session

                def _dml_session(_ort, path, device, sess_threads=0, cuda_options=None):
                    return make_session(path, sess_threads)

                lynx_reader._session = _dml_session
                try:
                    self.reader = TableReader(Path(model_dir), device="cpu", build="fp32", threads=threads)
                finally:
                    lynx_reader._session = orig_session
        else:
            self.reader = TableReader(Path(model_dir), device="cpu", build="fp32", threads=threads)

    def read_many(self, crops):
        return self.reader.read_many(crops)
