"""Upstream LynxTSR table-structure integration."""
from pathlib import Path


class LynxTableStructure:
    """Batched CPU reader around the upstream ONNX Runtime implementation."""

    def __init__(self, model_dir, threads=0):
        from lynxtsr import TableReader

        self.reader = TableReader(Path(model_dir), device="cpu", build="fp32", threads=threads)

    def read_many(self, crops):
        return self.reader.read_many(crops)
