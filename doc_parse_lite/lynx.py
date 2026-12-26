"""LynxTSR table-structure integration (CPU and DirectML compatible).

Supports both:
- Fine-tuned docTR LynxTSR ONNX exports (`eyes_splitter.onnx` taking float32 NCHW input `x`
  at any even square canvas size, e.g. 768x768, normalized with mean=(0.406, 0.456, 0.485),
  std=(0.225, 0.224, 0.229)).
- Official upstream LynxTSR 0.2.0 488x488 uint8 NHWC (`canvas`) ONNX weights via `TableReader`.
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import onnx_cpu

_PATCH_LOCK = threading.Lock()
_GLUE_LOCK = threading.Lock()
_DOCTR_MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32).reshape(1, 1, 3)
_DOCTR_STD = np.array([0.225, 0.224, 0.229], dtype=np.float32).reshape(1, 1, 3)


def _with_glue_size(size, fn):
    import lynxtsr.glue as glue

    with _GLUE_LOCK:
        old = (glue.CANVAS, glue.POS, glue.BAND)
        glue.CANVAS = float(size)
        glue.POS = size // 2
        glue.BAND = glue.CANVAS / glue.POS
        try:
            return fn(glue)
        finally:
            glue.CANVAS, glue.POS, glue.BAND = old


class _DocTRLynxReader:
    """Reader for fine-tuned docTR LynxTSR NCHW float32 ONNX exports (e.g. 768x768)."""

    def __init__(self, splitter, head, canvas_size):
        self.splitter = splitter
        self.head = head
        self.canvas_size = int(canvas_size)

    def read_many(self, crops):
        from lynxtsr.table import Table

        size = self.canvas_size
        out = []
        for im in crops:
            t0 = time.perf_counter()
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            elif im.shape[2] == 4:
                im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
            h, w = im.shape[:2]
            canvas = np.zeros((size, size, 3), dtype=np.uint8)
            down, across, text = _with_glue_size(
                size,
                lambda glue: (*glue.canvas_into(im, canvas), glue.text_map(canvas, (h, w))),
            )
            # docTR LynxTSR expects RGB normalized with (0.406, 0.456, 0.485) / (0.225, 0.224, 0.229)
            rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
            x = ((rgb - _DOCTR_MEAN) / _DOCTR_STD).transpose(2, 0, 1)[None].astype(np.float32)
            rows, cols, counts, f0, f1 = self.splitter.run(None, {"x": x})

            def _cuts(glue):
                r = glue.CANVAS / max(h, w)
                scores = rows[0].copy()
                scores[down:] = -1e9
                rc = glue.row_cuts(scores)
                cc = glue.column_cuts(cols[0], across, int(counts[0].argmax()), text)
                ye = [0.0] + [(q + 0.5) * glue.BAND for q in rc] + [h * r]
                xe = [0.0] + [(q + 0.5) * glue.BAND for q in cc] + [w * r]
                nr, nc = len(ye) - 1, len(xe) - 1
                if nr * nc > glue.MAX_CELLS:
                    return r, ye, xe, None, (np.zeros((nr, nc), np.int64), list(range(nr)), list(range(nc)), False)
                return r, ye, xe, glue.cell_boxes(xe, ye).astype(np.float32), None

            r, ye, xe, boxes, fallback = _with_glue_size(size, _cuts)
            if fallback is not None:
                grid, kr, kc, merged = fallback
            else:
                lg, row_lg = self.head.run(None, {"f0": f0, "f1": f1, "boxes": boxes})
                grid, kr, kc = _with_glue_size(size, lambda glue: glue.printer(lg, row_lg))
                merged = True
            tbl = Table(
                grid,
                [ye[k] / r for k in kr] + [ye[-1] / r],
                [xe[k] / r for k in kc] + [xe[-1] / r],
                merged,
            )
            tbl.seconds = time.perf_counter() - t0
            out.append(tbl)
        return out


class LynxTableStructure:
    """Batched reader supporting fine-tuned docTR NCHW ONNX weights and official LynxTSR 488 weights.

    Routes sessions through `onnx_cpu.make_session` so both CPU and DirectML providers work uniformly.
    """

    def __init__(self, model_dir, threads=0):
        model_dir = Path(model_dir)
        splitter_path = model_dir / "eyes_splitter.onnx"
        head_path = model_dir / "head.onnx"
        splitter = onnx_cpu.make_session(splitter_path, threads)
        inp = splitter.get_inputs()[0]
        if inp.name == "x" and inp.type == "tensor(float)" and len(inp.shape) == 4:
            head = onnx_cpu.make_session(head_path, threads)
            canvas_size = int(inp.shape[-1])
            self.reader = _DocTRLynxReader(splitter, head, canvas_size)
            self.canvas_size = canvas_size
            return

        # Official upstream 488x488 uint8 NHWC weights: delegate to upstream TableReader (SHA-256 verified).
        del splitter
        from lynxtsr import TableReader
        import lynxtsr.reader as lynx_reader

        use_dml = getattr(onnx_cpu, "has_dml", lambda: False)()
        if use_dml:
            with _PATCH_LOCK:
                orig_session = lynx_reader._session

                def _dml_session(_ort, path, device, sess_threads=0, cuda_options=None):
                    return onnx_cpu.make_session(path, sess_threads)

                lynx_reader._session = _dml_session
                try:
                    self.reader = TableReader(model_dir, device="cpu", build="fp32", threads=threads)
                finally:
                    lynx_reader._session = orig_session
        else:
            self.reader = TableReader(model_dir, device="cpu", build="fp32", threads=threads)
        self.canvas_size = 488

    def read_many(self, crops):
        return self.reader.read_many(crops)
