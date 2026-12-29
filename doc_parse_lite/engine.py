"""doc-parse-lite engine on CPU ONNX Runtime: PP-DocLayoutV4 (layout + reading order) + PP-OCRv6_small det/rec.

Official ONNX exports run without PaddlePaddle. Detection is lazy (only pages needing OCR), recognition uses exact
dynamic batches rather than padded fixed batches, and table structure uses LynxTSR on CPU.
"""
import ctypes
import json
import logging
import math
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyclipper
import yaml

from .layout import decode_layout
from .onnx_cpu import make_session
from .paths import resolve_models_dir

ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = resolve_models_dir()
MODEL_DIR = MODELS_ROOT / "paddle"
LYNX_MODEL_DIR = MODELS_ROOT / "lynxtsr"
CHART_MODEL_DIR = MODELS_ROOT / "chart-type-class"
CHART_TYPE_MIN_CONFIDENCE = 0.8
LAYOUT_SIZE = 800
DET_SHAPE = (1600, 1152)  # H, W portrait canvas for text detection; landscape pages flip to (1152, 1600)
DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)
REC_H, REC_WIDTHS, REC_BATCH = 48, (320, 640, 1280), 8
REC_ZOOM = 4.0  # >zoom: PDF text lines outside tables are recognised from a render at this zoom (0 = page image)
IGNORED = set()  # kept for compatibility; layout labels are preserved rather than silently dropped
MARGIN_LABELS = {"header", "footer", "number", "aside_text"}
IMAGE_LABELS = {"image", "header_image", "footer_image", "seal"}
CHART = "chart"  # rendered as an image placeholder, but its text (title, axes, legend, data labels) is kept
CHART_VALUE = re.compile(r"^[(+\-−–]?[$£€¥]?\d[\d.,]*\)?\s?(%|bn|m|k)?$", re.I)  # a printed data value: 12.5%, -0.37, (3.1), £1,086m
# a label with its value(s) printed in the same phrase: "Others -63.30"; values need a sign, decimal mark or % so a
# label such as "Core 2" is never split
CHART_INLINE = re.compile(r"^(.*?[^\s\d(+\-−–$£€¥.,])((?:\s+(?:[(+\-−–][$£€¥]?\d[\d.,]*\)?%?|[$£€¥]?\d+[.,]\d+%?|\d+%))+)$")
MATHY = re.compile(r"[∑∫√∂∇≤≥≠≈±×÷∞∈∉⊂⊆∪∩→←⇒⇔]")
PDFIUM_LOCK = threading.RLock()  # PDFium (pypdfium2) is not thread-safe
WORD_GAP = 0.15  # a PDFium-generated space splits a word only if the glyph gap exceeds this fraction of line height


@dataclass
class PageResult:
    markdown: str
    blocks: list
    timings: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    ocr_lines: list = field(default_factory=list)
    zoom: float = 2.0


class ChartTypeClassifier:
    def __init__(self, threads=0, models_dir=None):
        models_root = resolve_models_dir(models_dir)
        chart_model_dir = models_root / "chart-type-class"
        self.classes = json.loads((chart_model_dir / "classes.json").read_text(encoding="utf-8"))
        self.size = json.loads((chart_model_dir / "preprocess.json").read_text(encoding="utf-8"))["img_size"]
        self.session = make_session(chart_model_dir / "model.onnx", threads)

    def predict(self, crop_bgr):
        if not crop_bgr.size:
            return None
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = self.size / max(h, w)
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
        image = np.empty((self.size, self.size, 3), np.uint8)
        image[:] = rgb[0, 0]
        y, x = (self.size - rh) // 2, (self.size - rw) // 2
        image[y:y + rh, x:x + rw] = resized
        tensor = (image.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {"image": tensor})[0].reshape(-1).copy()
        if len(logits) != len(self.classes):
            raise ValueError(f"chart classifier returned {len(logits)} logits for {len(self.classes)} classes")
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        index = int(probs.argmax())
        return self.classes[index], float(probs[index])


class PaddleOCRStack:
    def __init__(self, cpu_threads=0, layout_threshold=0.4, table_model="lynx", chart_type_mode="metadata",
                 models_dir=None):
        self.cpu_threads = cpu_threads
        self.threshold = layout_threshold
        self.models_root = resolve_models_dir(models_dir)
        self.model_dir = self.models_root / "paddle"
        self.lynx_model_dir = self.models_root / "lynxtsr"
        self.chart_model_dir = self.models_root / "chart-type-class"
        cfg = yaml.safe_load((self.model_dir / "layout" / "inference.yml").read_text(encoding="utf-8"))
        self.labels = cfg["label_list"]
        post = yaml.safe_load((self.model_dir / "det" / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]
        self.db = {k: post[k] for k in ("thresh", "box_thresh", "unclip_ratio", "max_candidates")}
        rec_cfg = yaml.safe_load((self.model_dir / "rec" / "inference.yml").read_text(encoding="utf-8"))
        self.charset = ["<blank>"] + [str(c) for c in rec_cfg["PostProcess"]["character_dict"]] + [" "]
        self.compile_s = {}
        self.layout = self._compile("layout")
        self.det = self._compile("det")
        self.rec = self._compile("rec")
        self._det_canvases = {}
        self._rec_buffers = OrderedDict()
        if table_model not in {"lynx", "rules"}:
            raise ValueError("table_model must be lynx or rules")
        self.table_model = table_model
        self.lynx = None
        if table_model == "lynx":
            from .lynx import LynxTableStructure

            t = time.time()
            self.lynx = LynxTableStructure(self.lynx_model_dir, cpu_threads)
            self.compile_s["lynx"] = round(time.time() - t, 1)
        if chart_type_mode not in {"off", "metadata"}:
            raise ValueError("chart_type_mode must be off or metadata")
        self.chart_type_mode = chart_type_mode
        self.chart_classifier = None
        if chart_type_mode != "off":
            model_file = self.chart_model_dir / "model.onnx"
            classes_file = self.chart_model_dir / "classes.json"
            preprocess_file = self.chart_model_dir / "preprocess.json"
            if model_file.is_file() and classes_file.is_file() and preprocess_file.is_file():
                t = time.time()
                self.chart_classifier = ChartTypeClassifier(cpu_threads, models_dir=self.models_root)
                self.compile_s["chart_type"] = round(time.time() - t, 1)
            else:
                logging.getLogger(__name__).warning(
                    "chart classifier not found under %s; continuing with chart classification disabled",
                    self.chart_model_dir,
                )

    def session_providers(self) -> dict[str, list[str]]:
        """Return actual active ONNX Runtime execution providers per loaded session."""
        def _provs(sess):
            return list(sess.get_providers()) if sess is not None and hasattr(sess, "get_providers") else []

        out = {
            "layout": _provs(self.layout),
            "det": _provs(self.det),
            "rec": _provs(self.rec),
        }
        if self.lynx is not None:
            reader = getattr(self.lynx, "reader", None)
            splitter = getattr(reader, "splitter", None)
            head = getattr(reader, "head", None)
            if splitter is not None:
                out["lynx_splitter"] = _provs(splitter)
            if head is not None:
                out["lynx_head"] = _provs(head)
        if self.chart_classifier is not None:
            out["chart_type"] = _provs(self.chart_classifier.session)
        return out

    def _compile(self, name, key=None):
        t = time.time()
        session = make_session(self.model_dir / name / "inference.onnx", self.cpu_threads)
        key = key or name
        self.compile_s[key] = round(time.time() - t, 1)
        return session

    # ---------- layout ----------
    def detect_layout(self, bgr):
        h, w = bgr.shape[:2]
        x = cv2.resize(bgr, (LAYOUT_SIZE, LAYOUT_SIZE), interpolation=cv2.INTER_CUBIC)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
        cv2.divide(x, 255.0, dst=x)
        x = x.transpose(2, 0, 1)[None]
        outputs = self.layout.run(None, {"im_shape": np.array([[LAYOUT_SIZE, LAYOUT_SIZE]], np.float32), "image": x,
                                         "scale_factor": np.array([[LAYOUT_SIZE / h, LAYOUT_SIZE / w]], np.float32)})
        return self._dedupe(decode_layout(outputs, h, w, self.labels, self.threshold))

    @staticmethod
    def _dedupe(regions):
        """Drop a region mostly covered by a higher-scoring one of the same label; sort by reading order."""
        regions.sort(key=lambda r: -r["score"])
        kept = []
        for r in regions:
            a = _area(r["bbox"])
            if any(k["label"] == r["label"] and _inter(r["bbox"], k["bbox"]) > 0.8 * a for k in kept):
                continue
            kept.append(r)
        return _column_order(sorted(kept, key=lambda r: r["order"]))

    # ---------- text detection (DB) ----------
    def _det_input(self, bgr):
        h, w = bgr.shape[:2]
        H, W = (DET_SHAPE[1], DET_SHAPE[0]) if w > h else DET_SHAPE
        s = min(H / h, W / w)
        nh, nw = int(h * s), int(w * s)
        canvas = self._det_canvases.get((H, W))
        if canvas is None:
            canvas = np.zeros((1, 3, H, W), np.float32)
            self._det_canvases[(H, W)] = canvas
        else:
            if nh < H:
                canvas[:, :, nh:, :] = 0.0
            if nw < W:
                canvas[:, :, :nh, nw:] = 0.0
        img = cv2.resize(bgr, (nw, nh)).astype(np.float32)
        cv2.divide(img, 255.0, dst=img)
        cv2.subtract(img, DET_MEAN, dst=img)
        cv2.divide(img, DET_STD, dst=img)
        canvas[0, :, :nh, :nw] = img.transpose(2, 0, 1)
        return {"x": canvas}, s, nh, nw

    def detect_text(self, bgr):
        feed, s, nh, nw = self._det_input(bgr)
        prob = self.det.run(None, feed)[0][0, 0][:nh, :nw]
        return [b / s for b in self._db_boxes(prob)]

    def _db_boxes(self, prob):
        bitmap = (prob > self.db["thresh"]).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours[: self.db["max_candidates"]]:
            if cv2.contourArea(c) < 4:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            mask = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(mask, [c - np.array([x, y], np.int32)], 1)
            if cv2.mean(prob[y:y + bh, x:x + bw], mask)[0] < self.db["box_thresh"]:
                continue
            rect = cv2.minAreaRect(c)
            poly = cv2.boxPoints(rect)
            area, peri = cv2.contourArea(poly), cv2.arcLength(poly, True)
            if peri == 0:
                continue
            off = pyclipper.PyclipperOffset()
            off.AddPath(poly.astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            exp = off.Execute(area * self.db["unclip_ratio"] / peri)
            if not exp:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(np.array(exp[0], np.float32)))
            if min(cv2.minAreaRect(box)[1]) < 3:
                continue
            boxes.append(_order_points(box))
        return boxes

    # ---------- recognition (CTC) ----------
    def recognize(self, bgr, boxes, hires=None):
        """CTC recognition. Lines wider than the largest input width are split at blank gaps and rejoined
        (squeezing a 4000 px line into 1280 px makes the recogniser output garbage). `hires` (see _hires) supplies a
        sharper render of the same page: boxes stay in page pixels and are scaled to it."""
        if hires and boxes:
            bgr, s = hires()
            boxes = [np.asarray(b, np.float32) * s for b in boxes]
        pieces, owner, joins = [], [], []
        for i, b in enumerate(boxes):
            for crop, gap_before in _split_long(_crop(bgr, b), REC_WIDTHS[-1]):
                pieces.append(crop)
                owner.append(i)
                joins.append(gap_before)
        results = self._recognize_crops(pieces)
        texts, confs = [""] * len(boxes), [[] for _ in boxes]
        for i, gap, (t, c) in zip(owner, joins, results):
            texts[i] = (texts[i] + (" " if gap and texts[i] else "") + t) if t else texts[i]
            if t:
                confs[i].append(c)
        return [(re.sub(r"\s{2,}", " ", t).strip(), float(np.mean(c)) if c else 0.0) for t, c in zip(texts, confs)]

    def _rec_buffer(self, batch, width):
        key = (batch, width)
        buf = self._rec_buffers.pop(key, None)
        if buf is None:
            buf = np.zeros((batch, 3, REC_H, width), np.float32)
        self._rec_buffers[key] = buf
        while len(self._rec_buffers) > 32:
            self._rec_buffers.popitem(last=False)
        return buf

    def _recognize_crops(self, crops):
        """Recognise crops at their exact aspect-ratio widths.

        CPU inference cost scales with the padded input width and batching gives little speed-up, so the old fixed
        320/640/1280 buckets wasted substantial work on short lines. Only crops with the same width share a batch;
        different widths are never padded up to a common bucket.
        """
        texts = [("", 0.0)] * len(crops)
        by_width = {}
        for i, c in enumerate(crops):
            need = max(8, math.ceil(REC_H * c.shape[1] / max(c.shape[0], 1)))
            by_width.setdefault(min(need, REC_WIDTHS[-1]), []).append(i)
        for width, idx in by_width.items():
            for k in range(0, len(idx), REC_BATCH):
                chunk = idx[k:k + REC_BATCH]
                batch = self._rec_buffer(len(chunk), width)
                for j, i in enumerate(chunk):
                    _rec_input(crops[i], width, batch[j])
                probs = self.rec.run(None, {"x": batch})[0]
                for j, i in enumerate(chunk):
                    texts[i] = self._ctc(probs[j])
        return texts

    def _ctc(self, p):
        ids, conf = p.argmax(-1), p.max(-1)
        keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
        text = "".join(self.charset[i] for i in ids[keep] if i < len(self.charset))
        return text, float(conf[keep].mean()) if keep.any() else 0.0

    # ---------- page ----------
    def parse_page(self, rgb, pdf_page=None, zoom=2.0, use_text_layer=False, on_event=None):
        emit = on_event or (lambda *_: None)
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        t0 = time.time()
        emit("stage", {"stage": "layout"})
        regions = self.detect_layout(bgr)
        t_layout = time.time() - t0
        # trusted: region -> PDF text; table_words: table/chart region -> PDF word items (exact text, never
        # straddles a cell border). Each word belongs to exactly one region (smallest containing its centre), the
        # same rule as for OCR lines, so overlapping regions don't duplicate text.
        # loose: phrases of clean PDF words outside every region (titles, legends the layout model missed)
        trusted, table_words, loose = {}, {}, []
        hires = _hires(pdf_page, zoom) if pdf_page is not None and REC_ZOOM > zoom else None
        if use_text_layer and pdf_page is not None:
            words = pdf_words(pdf_page)
            words = fix_pua(words, self.pua_map(bgr, words, zoom, hires))
            owner = {k: _owner([v * zoom for v in w[:4]], regions) for k, w in enumerate(words)}
            # a word outside every region that continues a line inside one (same row, word gap) joins that region:
            # the region box cut the line
            grown = True
            while grown:
                grown = False
                for k, o in owner.items():
                    if o is None and (j := _line_neighbour(words[k], words, owner)) is not None:
                        owner[k], grown = owner[j], True
            by_region = {}
            for k, o in owner.items():
                if o is not None:
                    by_region.setdefault(o, []).append(words[k])
            orphans = [_word_item(words[k], zoom) for k, o in owner.items() if o is None]
            loose = [p for p in _phrases(orphans)
                     if not any(map(_bad_char, p["text"])) and any(c.isalnum() for c in p["text"])]
            for i, ws in by_region.items():
                label = regions[i]["label"]
                if label in ("table", CHART):
                    if not any(_bad_char(c) for w in ws for c in w[4]):
                        table_words[i] = [_word_item(w, zoom) for w in ws]
                elif label not in IMAGE_LABELS:
                    text, ok = text_layer_text(ws)
                    if ok:
                        trusted[i] = text
        needed = {i for i, r in enumerate(regions)
                  if r["label"] not in IMAGE_LABELS and not _container_region(i, regions)}
        need_ocr = not needed <= (set(trusted) | set(table_words))
        if need_ocr or not regions:
            loose = []  # OCR runs on this page and already surfaces lines outside every region
        lines, t_det, t_rec = [], 0.0, 0.0
        t = time.time()
        if need_ocr or not regions:
            emit("stage", {"stage": "text detection"})
            boxes = self.detect_text(bgr)
            t_det = time.time() - t
            # Lines whose region already has PDF text, or is an image, would be discarded: skip them.
            rects = [[float(v) for v in (*b.min(0), *b.max(0))] for b in boxes]
            keep = [k for k, rect in enumerate(rects) if (o := _owner(rect, regions)) is None
                    or (o not in trusted and o not in table_words and regions[o]["label"] not in IMAGE_LABELS)]
            emit("stage", {"stage": f"recognising {len(keep)} lines"})
            t = time.time()
            # The sharper REC_ZOOM render helps running text but not short table-cell text (measured: CER over all
            # blocks down ~9%, table blocks slightly worse), so table lines are read from the page image.
            in_table = [k for k in keep if (o := _owner(rects[k], regions)) is not None and regions[o]["label"] == "table"]
            rest = [k for k in keep if k not in set(in_table)]
            for ks, src in ((in_table, None), (rest, hires)):
                for k, (text, conf) in zip(ks, self.recognize(bgr, [boxes[k] for k in ks], src)):
                    if text.strip():
                        lines.append({"bbox": rects[k], "text": text, "conf": conf})
            t_rec = time.time() - t
        owner = {k: o for k, ln in enumerate(lines) if (o := _owner(ln["bbox"], regions)) is not None}
        blocks, used, t_table = [], set(owner), 0.0
        lynx_results = {}
        if self.lynx is not None:
            jobs = []
            for i, r in enumerate(regions):
                if r["label"] != "table" or (not any(o == i for o in owner.values()) and i not in table_words):
                    continue
                crop, offset = _table_crop(bgr, r["bbox"])
                if crop.size:
                    jobs.append((i, crop, offset))
            if jobs:
                emit("stage", {"stage": f"table structure ({len(jobs)} tables)"})
                t = time.time()
                tables = self.lynx.read_many([crop for _, crop, _ in jobs])
                t_table += time.time() - t
                lynx_results = {i: (table, offset) for (i, _, offset), table in zip(jobs, tables)}
        for i, r in enumerate(regions):
            mine = [k for k, o in owner.items() if o == i]
            chart_info = None
            if r["label"] == "table" and not mine and i not in table_words:
                continue  # container box whose content belongs to smaller regions inside it
            src = "text" if i in trusted or i in table_words else ("ocr" if mine else "none")
            items, from_words = table_words.get(i) or [lines[k] for k in mine], i in table_words
            if r["label"] in IMAGE_LABELS:
                content = ""
            elif i in trusted:
                content = trusted[i]
            elif r["label"] == "table":
                emit("stage", {"stage": "table structure"})
                t = time.time()
                content = self.table_html(bgr, r["bbox"], items, from_words=from_words, lynx_result=lynx_results.get(i))
                t_table += time.time() - t
            elif r["label"] == CHART:
                if self.chart_classifier:
                    x1, y1 = max(0, int(r["bbox"][0])), max(0, int(r["bbox"][1]))
                    x2 = min(bgr.shape[1], math.ceil(r["bbox"][2]))
                    y2 = min(bgr.shape[0], math.ceil(r["bbox"][3]))
                    chart_info = self.chart_classifier.predict(bgr[y1:y2, x1:x2])
                content = chart_text(items, from_words)
            else:
                content = join_lines([lines[k] for k in mine])
            block = _block(len(blocks), r["label"], r["bbox"], content, src, r["score"])
            if chart_info:
                block["chart_type"] = {"label": chart_info[0], "confidence": round(chart_info[1], 4)}
            blocks.append(block)
        # OCR lines and PDF words outside every layout region (e.g. titles or chart legends the detector missed):
        # cluster them, keep grids as tables, and slot each cluster into reading order within its column (`_slot`).
        # A PDF text line cut off a text region (directly above or below it, within half a line) is joined to that
        # region's text instead.
        for pool, src in (([ln for k, ln in enumerate(lines) if k not in used], "ocr"), (loose, "text")):
            for cluster in cluster_lines(pool):
                bbox = [min(l["bbox"][0] for l in cluster), min(l["bbox"][1] for l in cluster),
                        max(l["bbox"][2] for l in cluster), max(l["bbox"][3] for l in cluster)]
                table = looks_like_table(cluster)
                label, content = ("table", lines_to_table(cluster)) if table else ("text", join_lines(cluster))
                cut = None
                if src == "text" and not table:
                    cut = _cut_target(bbox, float(np.median([l["bbox"][3] - l["bbox"][1] for l in cluster])), blocks)
                if cut is not None:
                    b = blocks[cut]
                    b["content"] = f"{content} {b['content']}" if bbox[1] < b["bbox"][1] else f"{b['content']} {content}"
                    b["bbox"] = b["bbox_pixels"] = [min(b["bbox"][0], bbox[0]), min(b["bbox"][1], bbox[1]),
                                                    max(b["bbox"][2], bbox[2]), max(b["bbox"][3], bbox[3])]
                    continue
                block = _block(0, label, bbox, content, src, float(np.mean([l["conf"] for l in cluster])))
                block["reason"] = "not in a layout region"
                blocks.insert(_slot(blocks, bbox), block)
        for i, b in enumerate(blocks):
            b["order"] = i
        counts = {"regions": len(regions), "lines": len(lines), "text": sum(b["source"] == "text" for b in blocks),
                  "ocr": sum(b["source"] == "ocr" for b in blocks), "skipped": sum(b["source"] == "none" for b in blocks)}
        timings = {"layout": round(t_layout, 2), "det": round(t_det, 2), "rec": round(t_rec, 2),
                   "table": round(t_table, 2), "total": round(time.time() - t0, 2)}
        from .markdown import page_markdown  # here, not at the top: markdown.py imports helpers from this module
        return PageResult(page_markdown(blocks), blocks, timings, counts, ocr_lines=lines, zoom=zoom)

    def pua_map(self, bgr, words, zoom, hires=None, per_char=3):
        """Learn what private-use code points in the PDF text layer stand for (fonts often map ligatures such as
        fi/fl/ff to U+E000.., differently per font): OCR a few words containing each (font, code point) and read
        the replacement off the known prefix/suffix. Returns {(font, char): replacement} for the code points
        resolved by a majority of their samples."""
        samples = {}
        for w in words:
            pua = [c for c in w[4] if unicodedata.category(c) == "Co"]
            if len(pua) == 1 and len(samples.setdefault((w[8], pua[0]), [])) < per_char:
                samples[(w[8], pua[0])].append(w)
        if not samples:
            return {}
        words = [w for ws in samples.values() for w in ws]
        boxes = [(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * zoom + [[-2, -2], [2, -2], [2, 2], [-2, 2]]).astype(np.float32)
                 for x0, y0, x1, y1 in (w[:4] for w in words)]
        votes = {}
        for w, (ocr, _) in zip(words, self.recognize(bgr, boxes, hires)):
            ocr = unicodedata.normalize("NFKC", ocr).strip()
            ch = next(c for c in w[4] if unicodedata.category(c) == "Co")
            pre, suf = w[4].split(ch)
            if ocr.startswith(pre) and ocr.endswith(suf) and len(ocr) > len(pre) + len(suf):
                mid = ocr[len(pre):len(ocr) - len(suf)]
                if len(mid) <= 3 and mid.isalpha():
                    votes.setdefault((w[8], ch), []).append(mid)
        out = {}
        for key, v in votes.items():
            best = max(set(v), key=v.count)
            if v.count(best) * 2 > len(samples[key]):
                out[key] = best
        return out

    def table_html(self, bgr, bbox, lines, from_words=False, lynx_result=None):
        """Table HTML. `lines` are OCR lines, or PDF words when `from_words`.

        LynxTSR predicts the row/column grid and merged cells from the padded table crop. Detected cells are
        filled with PDF words or OCR lines (straddled OCR lines are split horizontally at whitespace valleys and
        re-recognised). Falls back to line-position rules if no grid is produced."""
        if not lines:
            return ""
        if self.lynx is not None:
            if lynx_result is None:
                crop, offset = _table_crop(bgr, bbox)
                if not crop.size:
                    return ""
                lynx_result = (self.lynx.read_many([crop])[0], offset)
            table, offset = lynx_result
            html, _ = lynx_grid_table(
                table,
                lines,
                offset,
                None if from_words else lambda values, boxes: self._split_at_cells(bgr, values, boxes),
            )
            if html:
                return html
        if from_words:
            lines = _phrases(lines)
        return lines_to_table(lines)

    def _split_at_cells(self, bgr, lines, cells):
        """OCR lines spanning several columns (e.g. "42.3 0.0" read as one line) are cut at the cell borders and
        each piece is recognised again. Vertically straddled lines (same column) are left intact so a line is never
        duplicated across rows, and horizontal cuts snap to whitespace valleys so words are not sliced mid-glyph."""
        out, jobs = [], []
        h_img, w_img = bgr.shape[:2]
        for ln in lines:
            parts = _straddled(ln["bbox"], cells)
            if not parts:
                out.append(ln)
                continue
            x0, y0, x1, y1 = ln["bbox"]
            # Collapse vertically stacked cells into distinct horizontal spans.
            raw = sorted((max(x0, p[0]), min(x1, p[2])) for p in parts if min(x1, p[2]) - max(x0, p[0]) > 2)
            spans = []
            for a, b in raw:
                if spans and _overlap(a, b, spans[-1][0], spans[-1][1]) >= 0.5 * min(b - a, spans[-1][1] - spans[-1][0]):
                    spans[-1] = [min(spans[-1][0], a), max(spans[-1][1], b)]
                else:
                    spans.append([a, b])
            if len(spans) < 2:
                out.append(ln)
                continue
            # Make adjacent spans non-overlapping at their midpoints, then snap each cut to a whitespace valley.
            cuts = []
            for i in range(len(spans) - 1):
                cuts.append((spans[i][1] + spans[i + 1][0]) / 2 if spans[i][1] > spans[i + 1][0] else spans[i][1])
            iy0, iy1 = max(0, int(y0)), min(h_img, int(math.ceil(y1)))
            ix0, ix1 = max(0, int(x0)), min(w_img, int(math.ceil(x1)))
            line_h = max(1.0, y1 - y0)
            snapped = []
            if iy1 > iy0 and ix1 > ix0:
                strip = cv2.cvtColor(bgr[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2GRAY)
                if strip.shape[0] >= 5:
                    strip = strip[1:-1]
                col_ink = np.abs(strip.astype(np.float32) - float(np.median(strip))).max(axis=0)
                blank = col_ink < 25.0
                min_gap = max(3, int(round(0.2 * line_h)))
                radius = max(4, int(round(0.5 * line_h)))
                prev_cut = x0
                for idx, cx in enumerate(cuts):
                    next_lim = cuts[idx + 1] if idx + 1 < len(cuts) else x1
                    lo = max(int(math.ceil(prev_cut)) - ix0 + 1, int(round(cx)) - ix0 - radius, 0)
                    hi = min(int(math.floor(next_lim)) - ix0 - 1, int(round(cx)) - ix0 + radius, len(blank))
                    best_x = None
                    if hi > lo:
                        # Find blank runs of width >= min_gap inside [lo, hi] and pick the one nearest to cx.
                        best_d = float("inf")
                        run_start = None
                        for j in range(lo, hi + 1):
                            is_b = j < hi and bool(blank[j])
                            if is_b and run_start is None:
                                run_start = j
                            elif not is_b and run_start is not None:
                                if j - run_start >= min_gap:
                                    mid_x = ix0 + (run_start + j) / 2.0
                                    d = abs(mid_x - cx)
                                    if d < best_d:
                                        best_d, best_x = d, mid_x
                                run_start = None
                    if best_x is not None:
                        snapped.append(best_x)
                        prev_cut = best_x
            if not snapped:
                out.append(ln)
                continue
            edges = [x0] + snapped + [x1]
            for a, b in zip(edges, edges[1:]):
                if b - a > 2:
                    jobs.append([a, y0, b, y1])
        if jobs:
            quads = [np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32) for b in jobs]
            out += [{"bbox": b, "text": t, "conf": c} for b, (t, c) in zip(jobs, self.recognize(bgr, quads)) if t]
        return out


# ---------- helpers ----------
def _table_crop(bgr, bbox, pad=6):
    x1, y1 = max(0, int(bbox[0]) - pad), max(0, int(bbox[1]) - pad)
    x2, y2 = min(bgr.shape[1], int(bbox[2]) + pad), min(bgr.shape[0], int(bbox[3]) + pad)
    return np.ascontiguousarray(bgr[y1:y2, x1:x2]), (x1, y1)


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _center_in(b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def _owner(bbox, regions):
    """Index of the smallest region containing bbox's centre (a table drawn inside a chart box keeps its own
    lines instead of losing them to the chart), or None."""
    hits = [i for i, r in enumerate(regions) if _center_in(bbox, r["bbox"])]
    return min(hits, key=lambda i: _area(regions[i]["bbox"])) if hits else None


def _container_region(index, regions):
    """Whether a region is a low-scoring duplicate enclosing at least two smaller regions.

    PP-DocLayoutV4 occasionally emits both individual text lines and a loose box around them. Ownership already
    goes to the smaller boxes, so the duplicate can never acquire text; treating it as needed would trigger OCR on
    otherwise fully trusted born-digital pages.
    """
    outer = regions[index]["bbox"]
    outer_area = _area(outer)
    children = 0
    for j, region in enumerate(regions):
        if j != index and _area(region["bbox"]) < 0.9 * outer_area and _center_in(region["bbox"], outer):
            children += 1
    return children >= 2


def _order_points(pts):
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _crop(bgr, box):
    w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    w, h = max(w, 1), max(h, 1)
    M = cv2.getPerspectiveTransform(box, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    crop = cv2.warpPerspective(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(crop) if h / w >= 1.5 else crop


def _split_long(crop, max_w):
    """Split a line crop whose width at REC_H would exceed max_w into pieces, cutting at blank columns.

    Yields (piece, gap_before): gap_before is True when the cut fell in white space (rejoin with a space).
    """
    h, w = crop.shape[:2]
    scale = REC_H / max(h, 1)
    if w * scale <= max_w:
        yield crop, False
        return
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    col = ink.sum(0)
    target = int(0.9 * max_w / scale)  # source pixels per piece, with slack to find a gap
    start, first = 0, True
    while start < w:
        end = start + target
        if end >= w:
            yield crop[:, start:], not first
            return
        window = col[max(start + target // 2, end - target // 3):end]
        blank = np.flatnonzero(window == window.min())
        # middle of the longest run of the emptiest columns
        runs = np.split(blank, np.flatnonzero(np.diff(blank) > 1) + 1)
        best = max(runs, key=len)
        cut = max(start + target // 2, end - target // 3) + int(best[len(best) // 2])
        yield crop[:, start:cut], not first
        first = False
        start = cut


def _rec_input(crop, width, out=None):
    h, w = crop.shape[:2]
    nw = min(width, max(1, math.ceil(REC_H * w / h)))
    img = cv2.resize(crop, (nw, REC_H)).astype(np.float32) / 255.0
    if out is None:
        out = np.zeros((3, REC_H, width), np.float32)
    elif nw < width:
        out.fill(0.0)
    out[:, :, :nw] = ((img - 0.5) / 0.5).transpose(2, 0, 1)
    return out


def _rows(lines):
    """Group lines into visual rows (vertical overlap), each sorted left to right."""
    rows = []
    for ln in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
        cy, hh = (ln["bbox"][1] + ln["bbox"][3]) / 2, ln["bbox"][3] - ln["bbox"][1]
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * max(hh, rows[-1]["h"]):
            rows[-1]["items"].append(ln)
        else:
            rows.append({"cy": cy, "h": hh, "items": [ln]})
    return [sorted(r["items"], key=lambda l: l["bbox"][0]) for r in rows]


def _columns(items):
    """Group items into visual columns (horizontal overlap), left to right, each sorted top to bottom."""
    cols = []
    for it in sorted(items, key=lambda i: i["bbox"][0]):
        if cols and _overlap(it["bbox"][0], it["bbox"][2], cols[-1][0], cols[-1][1]) > 0:
            cols[-1][1] = max(cols[-1][1], it["bbox"][2])
            cols[-1][2].append(it)
        else:
            cols.append([it["bbox"][0], it["bbox"][2], [it]])
    return [sorted(c[2], key=lambda i: i["bbox"][1]) for c in cols]


def cluster_lines(lines):
    """Group lines into connected components: vertically adjacent lines (within ~1 line height), or lines on
    the same row up to ~10 line heights apart (label ... value pairs in legends and borderless tables)."""
    if not lines:
        return []
    gap = float(np.median([l["bbox"][3] - l["bbox"][1] for l in lines]))
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            b = lines[j]
            dx = max(0, max(a["bbox"][0], b["bbox"][0]) - min(a["bbox"][2], b["bbox"][2]))
            dy = max(0, max(a["bbox"][1], b["bbox"][1]) - min(a["bbox"][3], b["bbox"][3]))
            y_ov = _overlap(a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3])
            same_row = y_ov >= 0.5 * min(a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1])
            if (dx <= 2 * gap and dy <= gap) or (same_row and dx <= 10 * gap):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(lines)):
        groups.setdefault(find(i), []).append(lines[i])
    return sorted(groups.values(), key=lambda g: (min(l["bbox"][1] for l in g), min(l["bbox"][0] for l in g)))


def looks_like_table(lines):
    rows = _rows(lines)
    return len(rows) >= 2 and sum(len(r) >= 2 for r in rows) >= max(2, 0.6 * len(rows))


def chart_text(items, from_words=False):
    """Text printed on a chart: items (OCR lines, or PDF words when `from_words`) are clustered like loose page
    text; a cluster laid out as a grid (legend labels with values, a data table) becomes an HTML table, the rest
    (title, axis labels) plain text. Parts are separated by blank lines."""
    lines = _phrases(items) if from_words else items
    parts = []
    if found := chart_values(lines):
        parts.append(found[0])
        lines = [l for l in lines if id(l) not in found[1]]
    return "\n\n".join(parts + [lines_to_table(c) if looks_like_table(c) else join_lines(c) for c in cluster_lines(lines)])


def chart_values(lines):
    """Table of the values a chart prints, keyed by its category labels: (html, ids of the lines used) or None.

    Only printed text is paired; nothing is read from bar heights, positions on a value axis or angles. Categories
    are a row of labels with the values above them (column charts) or a left/right-aligned column of labels with
    the values to their right (bar charts). Each value inside the category span goes to the category whose centre
    is clearly nearest; the table is produced only if that is unambiguous for every such value and every category
    gets the same number of values (one per series). Otherwise None and the chart keeps its plain text."""
    is_value = lambda l: bool(CHART_VALUE.match(l["text"].strip()))
    # rotated text is an axis title or rotated axis label, never a value or a category. It is taller than wide *and*
    # taller than a text line; short horizontal labels such as "7.0" can be taller than wide too.
    line_h = float(np.median([min(l["bbox"][2] - l["bbox"][0], l["bbox"][3] - l["bbox"][1]) for l in lines])) if lines else 0.0
    lines = [l for l in lines if l["bbox"][3] - l["bbox"][1] <= max(l["bbox"][2] - l["bbox"][0], 1.5 * line_h)]
    values = [l for l in lines if is_value(l)]
    ticks = _axis_ticks(values)
    values = [v for v in values if id(v) not in ticks]
    if len(values) < 2:
        return None
    labels = [l for l in lines if not is_value(l) and any(c.isalnum() for c in l["text"])]
    # a category row is all labels, or all numbers (years); a row mixing both is data, not an axis
    tries = [(row, 0) for row in _rows([l for l in lines if id(l) not in ticks]) if len(row) >= 2
             and len({is_value(l) for l in row}) == 1 and all(any(c.isalnum() for c in l["text"]) for l in row)]
    for edge in (0, 2):  # left-aligned, right-aligned label columns
        groups = []
        for l in sorted(labels, key=lambda l: l["bbox"][edge]):
            if groups and l["bbox"][edge] - groups[-1][-1]["bbox"][edge] <= 0.5 * (l["bbox"][3] - l["bbox"][1]):
                groups[-1].append(l)
            else:
                groups.append([l])
        tries += [(g, 1) for g in groups if len(g) >= 2]
    best = None
    for cats, axis in tries:
        res = _pair_values(cats, [v for v in values if not any(v is c for c in cats)], axis, labels)
        if res and (best is None or len(res[1]) > len(best[1])):
            best = res
    return best


def _number(text):
    t = text.strip().replace("−", "-").replace("–", "-")
    neg = t.startswith("(") and t.endswith(")")
    t = re.sub(r"[^\d.,\-+]", "", t)
    t = t.replace(",", "") if "." in t else t.replace(",", ".")
    try:
        return -float(t) if neg else float(t)
    except ValueError:
        return None


def _axis_ticks(values):
    """ids of value labels forming a value-axis scale: 3+ numbers in one column (or one row), evenly spaced in
    value (60%, 40%, 20%, 0%, ... or 0 5 10 15). Data labels are never evenly spaced like that by design."""
    out = set()
    columns = []
    for v in sorted(values, key=lambda v: v["bbox"][2]):  # right-aligned tick columns
        if columns and v["bbox"][2] - columns[-1][-1]["bbox"][2] <= 0.5 * (v["bbox"][3] - v["bbox"][1]):
            columns[-1].append(v)
        else:
            columns.append([v])
    for group, key in [(c, 1) for c in columns] + [(r, 0) for r in _rows(values)]:
        if len(group) < 3:
            continue
        group = sorted(group, key=lambda v: v["bbox"][key])
        nums = [_number(v["text"]) for v in group]
        if None in nums:
            continue
        d = np.diff(nums)
        if abs(d).min() > 0 and d.max() - d.min() <= 1e-6 + 0.01 * abs(d).mean():
            out |= {id(v) for v in group}
    return out


def _pair_values(cats, values, a, labels):
    """a = 0: categories spread along x, values above them; a = 1: categories along y, values to their right.
    Any other label between a value and the category axis that is nearer to the value than its category makes the
    pairing ambiguous. A category printed together with its value(s) ("Others -63.30") is split."""
    cats = sorted(cats, key=lambda c: c["bbox"][a] + c["bbox"][a + 2])
    centre = [(c["bbox"][a] + c["bbox"][a + 2]) / 2 for c in cats]
    tol = 0.5 * float(np.median([c["bbox"][3] - c["bbox"][1] for c in cats]))
    if min(np.diff(centre)) < tol:
        return None  # labels stacked at the same position along the axis: not a category axis
    lo, hi = min(c["bbox"][a] for c in cats) - tol, max(c["bbox"][a + 2] for c in cats) + tol
    spacing = float(np.median(np.diff(centre)))
    numeric = all(CHART_VALUE.match(c["text"].strip()) for c in cats)  # e.g. years; also how value-axis ticks look
    edge = min(c["bbox"][1] for c in cats) + tol if a == 0 else max(c["bbox"][2] for c in cats) - tol
    far = max(c["bbox"][3] for c in cats) + tol if a == 0 else min(c["bbox"][0] for c in cats) - tol
    others = [l for l in labels if not any(l is c for c in cats)]
    got = [[] for _ in cats]
    for v in values:
        b = v["bbox"]
        vc = (b[a] + b[a + 2]) / 2
        if b[3] > edge if a == 0 else b[0] < edge:
            continue  # on the other side of the category axis
        if not lo <= vc <= hi:
            return None  # a value beside the category span: the category axis is incomplete
        d = sorted((abs(vc - x), k) for k, x in enumerate(centre))
        if d[0][0] > 0.6 * d[1][0] or d[0][0] > (0.35 if numeric else 0.6) * spacing:
            return None  # ambiguous: don't guess
        between = [l for l in others if (b[3] <= (l["bbox"][1] + l["bbox"][3]) / 2 <= far if a == 0
                                         else far <= (l["bbox"][0] + l["bbox"][2]) / 2 <= b[0])]
        if any(abs((l["bbox"][a] + l["bbox"][a + 2]) / 2 - vc) < d[0][0] for l in between):
            return None  # an unlisted label is closer: the category axis is incomplete
        got[d[0][1]].append(v)
    k = max(len(g) for g in got)
    if k == 0:
        return None
    texts, shapes = [], set()
    for c, g in zip(cats, got):
        # values of one category grouped per bar: column charts by x-overlap (left to right, then top to bottom
        # within a column), bar charts by visual row (top to bottom, then left to right)
        bars = _columns(g) if a == 0 else _rows(g)
        name, vals = c["text"], [v["text"] for bar in bars for v in bar]
        if g:
            shapes.add(tuple(len(bar) for bar in bars))
        elif (m := CHART_INLINE.match(name)) and len(m.group(2).split()) == k:
            name, vals = m.group(1), m.group(2).split()
        if len(vals) != k:
            return None
        texts.append((name, vals))
    if len(shapes) > 1:
        return None  # categories laid out differently: which value belongs to which series is unclear
    rows = "".join(f"<tr><td>{_esc(n)}</td>" + "".join(f"<td>{_esc(v)}</td>" for v in vals) + "</tr>" for n, vals in texts)
    return "<table>" + rows + "</table>", {id(x) for x in cats} | {id(v) for g in got for v in g}


def _same_column(a, b):
    """Boxes share a column: their x-ranges overlap by at least half the narrower one."""
    return _overlap(a[0], a[2], b[0], b[2]) >= 0.5 * min(a[2] - a[0], b[2] - b[0])


def _column_order(regions):
    """The layout model's reading order, with each run of consecutive regions in one column read top to bottom.
    The model occasionally reads such a run upwards (a title after its text, list items in reverse); the order
    between columns is kept as the model gives it."""
    out, run = [], []
    for r in regions:
        if run and not _same_column(run[-1]["bbox"], r["bbox"]):
            out += sorted(run, key=lambda q: q["bbox"][1])
            run = []
        run.append(r)
    return out + sorted(run, key=lambda q: q["bbox"][1])


def _slot(blocks, bbox):
    """Reading-order index for a block outside every region: before the first block (in reading order) below it in
    its column, else after the last block above it in its column, else next to the nearest block."""
    cy = (bbox[1] + bbox[3]) / 2
    col = [i for i, b in enumerate(blocks) if _same_column(b["bbox"], bbox)]
    below = [i for i in col if blocks[i]["bbox"][1] >= cy]
    if below:
        return min(below)
    above = [i for i in col if blocks[i]["bbox"][3] <= cy]
    if above:
        return max(above) + 1
    at = nearest_block(blocks, bbox)
    return len(blocks) if at is None else at if bbox[3] <= blocks[at]["bbox"][1] else at + 1


def nearest_block(blocks, bbox):
    """Index of the block closest to bbox (edge distance), preferring blocks that share its vertical band."""
    best, best_d = None, float("inf")
    for i, b in enumerate(blocks):
        r = b["bbox"]
        dx = max(0, max(r[0], bbox[0]) - min(r[2], bbox[2]))
        dy = max(0, max(r[1], bbox[1]) - min(r[3], bbox[3]))
        d = dx + 2 * dy
        if d < best_d:
            best, best_d = i, d
    return best


def join_lines(lines):
    text = ""
    for row in _rows(lines):
        line = " ".join(l["text"] for l in row)
        text = text[:-1] + line if text.endswith("-") and line[:1].islower() else (text + " " + line if text else line)
    return text.strip()


def lines_to_table(lines):
    """Heuristic table (no structure model).

    Columns = bands of overlapping x-ranges (so right-aligned values of different widths share a column);
    lines spanning most of the table are ignored when forming bands. Rows = vertical overlap; a row with an
    empty first column is a wrapped continuation and is merged into the row above.
    """
    rows = _rows(lines)
    if not rows:
        return ""
    x0 = min(l["bbox"][0] for r in rows for l in r)
    x1 = max(l["bbox"][2] for r in rows for l in r)
    narrow = sorted((l["bbox"][0], l["bbox"][2]) for r in rows for l in r if l["bbox"][2] - l["bbox"][0] < 0.6 * (x1 - x0))
    bands = []
    for a, b in narrow or [(x0, x1)]:
        if bands and a <= bands[-1][1] + 4:
            bands[-1][1] = max(bands[-1][1], b)
        else:
            bands.append([a, b])

    def band(l):
        ov = [_overlap(l["bbox"][0], l["bbox"][2], a, b) for a, b in bands]
        return int(np.argmax(ov)) if max(ov) > 0 else int(np.argmin([abs(l["bbox"][0] - a) for a, _ in bands]))

    table = []
    for row in rows:
        cells = [""] * len(bands)
        for l in row:
            c = band(l)
            cells[c] = (cells[c] + " " + l["text"]).strip()
        if table and not cells[0] and any(cells):
            table[-1] = [(p + " " + c).strip() for p, c in zip(table[-1], cells)]
        else:
            table.append(cells)
    return "<table>" + "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>" for r in table) + "</table>"


def _nms(cells, iou=0.5, contain=0.8):
    """Greedy NMS by score; also drops a box mostly inside a higher-scoring one."""
    kept = []
    for c in sorted(cells, key=lambda c: -c["score"]):
        b, a = c["bbox"], _area(c["bbox"])
        if all((i := _inter(b, k["bbox"])) < iou * (a + _area(k["bbox"]) - i) and i < contain * min(a, _area(k["bbox"]))
               for k in kept):
            kept.append(c)
    return kept


def _straddled(bbox, cells):
    """Boxes of the cells a text item spans, or [] when it sits (mostly) inside one cell. Shared rule for OCR lines
    (_split_at_cells) and PDF words (_cut_words)."""
    a = _area(bbox) or 1
    parts = [c["bbox"] for c in cells if _inter(bbox, c["bbox"]) >= 0.15 * a]
    return [] if len(parts) < 2 or max(_inter(bbox, p) for p in parts) >= 0.75 * a else parts


def _cut_words(words, cells):
    """PDF words spanning several cells (tight tables where no space glyph separates two columns) are cut at the
    cell borders using their character boxes: each character goes to the cell holding its centre, consecutive
    characters of the same cell form a new word. Exact: no re-recognition."""
    out = []
    for w in words:
        chars = w.get("chars") or []
        parts = _straddled(w["bbox"], cells) if len(chars) == len(w["text"]) else []
        if not parts:
            out.append(w)
            continue
        runs = []
        for ch, b in zip(w["text"], chars):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            k = next((j for j, p in enumerate(parts) if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]), runs[-1][0] if runs else None)
            if runs and runs[-1][0] == k:
                runs[-1][1] += ch
                runs[-1][2].append(b)
            else:
                runs.append([k, ch, [b]])
        for _, text, boxes in runs:
            out.append({**w, "text": text, "chars": boxes, "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                                    max(b[2] for b in boxes), max(b[3] for b in boxes)]})
    return out


def _phrases(items):
    """Merge word-level items into phrases: same visual row, horizontal gap below ~0.6 line height."""
    out = []
    for row in _rows(items):
        for it in row:
            p = out[-1] if out and out[-1]["_row"] is row else None
            h = it["bbox"][3] - it["bbox"][1]
            if p and it["bbox"][0] - p["bbox"][2] <= 0.6 * h:
                p["text"] += " " + it["text"]
                p["bbox"] = [min(p["bbox"][0], it["bbox"][0]), min(p["bbox"][1], it["bbox"][1]),
                             max(p["bbox"][2], it["bbox"][2]), max(p["bbox"][3], it["bbox"][3])]
            else:
                out.append({**it, "bbox": list(it["bbox"]), "_row": row})
    for p in out:
        del p["_row"]
    return out


def lynx_grid_table(table, items, offset, split_ocr=None):
    """Build a table from LynxTSR's exact grid and merged-cell spans.

    Text items are assigned by overlap, then nearest centre; empty rows and columns are pruned. OCR lines and PDF
    words are first cut at cell borders by the caller-supplied splitter / `_cut_words`, as in the previous pipeline.
    """
    xoff, yoff = offset
    cells = []
    for src in table.cells:
        x0, y0, x1, y1 = src.box
        cells.append({
            "bbox": [x0 + xoff, y0 + yoff, x1 + xoff, y1 + yoff],
            "span": (src.row, src.row + src.row_span, src.col, src.col + src.col_span),
            "items": [],
        })
    if not cells:
        return "", []

    grid = [[None] * table.n_cols for _ in range(table.n_rows)]
    for cell in cells:
        r0, r1, c0, c1 = cell["span"]
        for r in range(max(0, r0), min(table.n_rows, r1)):
            for c in range(max(0, c0), min(table.n_cols, c1)):
                grid[r][c] = cell

    box_cells = [{"bbox": cell["bbox"], "score": 1.0} for cell in cells]
    items = split_ocr(items, box_cells) if split_ocr is not None else _cut_words(items, box_cells)
    for item in items:
        overlaps = [_inter(item["bbox"], cell["bbox"]) for cell in cells]
        if max(overlaps, default=0) > 0:
            target = int(np.argmax(overlaps))
        else:
            cx, cy = (item["bbox"][0] + item["bbox"][2]) / 2, (item["bbox"][1] + item["bbox"][3]) / 2
            target = int(np.argmin([
                ((cell["bbox"][0] + cell["bbox"][2]) / 2 - cx) ** 2
                + ((cell["bbox"][1] + cell["bbox"][3]) / 2 - cy) ** 2
                for cell in cells
            ]))
        cells[target]["items"].append(item)

    for cell in cells:
        cell["text"] = _esc(join_lines(cell["items"]))
    keep_r = [r for r in range(table.n_rows) if any(grid[r][c] is not None and grid[r][c]["text"] for c in range(table.n_cols))]
    keep_c = [c for c in range(table.n_cols) if any(grid[r][c] is not None and grid[r][c]["text"] for r in range(table.n_rows))]
    if not keep_r or not keep_c:
        return "", []
    output, done = [], set()
    for r in keep_r:
        output.append("<tr>")
        for c in keep_c:
            cell = grid[r][c]
            if cell is None or id(cell) in done:
                continue
            done.add(id(cell))
            r0, r1, c0, c1 = cell["span"]
            rs, cs = sum(r0 <= x < r1 for x in keep_r), sum(c0 <= x < c1 for x in keep_c)
            attrs = (f' rowspan="{rs}"' if rs > 1 else "")
            attrs += f' colspan="{cs}"' if cs > 1 else ""
            output.append(f"<td{attrs}>{cell['text']}</td>")
        output.append("</tr>")
    return "<table>" + "".join(output) + "</table>", cells

def _overlap(a1, a2, b1, b2):
    return max(0.0, min(a2, b2) - max(a1, b1))


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _block(order, label, bbox, content, source, score):
    return {"order": order, "label": label, "class": label, "bbox": [float(v) for v in bbox],
            "bbox_pixels": [float(v) for v in bbox], "content": content, "source": source, "score": round(score, 3)}


def pdf_words(pdf_page):
    """Page words as (x0, y0, x1, y1, text, block, line, word, font, chars): PDF points, origin top-left of the
    rendered (rotated, cropped) page, i.e. render pixels / zoom. `block` is 0, `line` counts PDFium line breaks,
    `word` is the index of the first character; `font` is only filled for words containing private-use characters
    (see fix_pua); `chars` holds one box per character of `text` (used to cut words at table cell borders).

    PDFium exposes characters, not words. A word ends at a real whitespace character or a line break; at a
    whitespace character PDFium *generated* from glyph spacing only if the gap is a real word gap (> WORD_GAP of
    the line height), so letter-spaced text ("F u n d") stays one word. Glyphs without a Unicode mapping become
    U+FFFD, which marks the region as untrusted like MuPDF did."""
    import pypdfium2.raw as C
    with PDFIUM_LOCK:
        tp = pdf_page.get_textpage()
        n = tp.count_chars()
        if not n:
            return []
        W, H = pdf_page.get_width(), pdf_page.get_height()
        dx, dy, k = ctypes.c_int(), ctypes.c_int(), 100  # device space in 1/100 pt for sub-point precision

        def device(x, y):
            C.FPDF_PageToDevice(pdf_page.raw, 0, 0, int(W * k), int(H * k), 0, x, y, ctypes.byref(dx), ctypes.byref(dy))
            return np.array([dx.value, dy.value], np.float64) / k

        # text space -> rendered page (rotation, crop box, y flip) is affine: sample it once
        o = device(0, 0)
        ex, ey = (device(1000, 0) - o) / 1000, (device(0, 1000) - o) / 1000

        def to_page(l, b, r, t):
            (x0, y0), (x1, y1) = o + l * ex + t * ey, o + r * ex + b * ey
            return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

        # words are built in PDFium text space (unrotated, y up: l, b, r, t) so gap tests don't depend on /Rotate;
        # finished word and character boxes are mapped to the rendered page's top-left coordinates.
        out, cur, line, pending = [], None, 0, False  # pending: a generated space precedes the next glyph

        def flush():
            nonlocal cur
            if cur:
                font = _font_name(C, tp.raw, cur[7]) if any(unicodedata.category(c) == "Co" for c in cur[4]) else ""
                out.append((*to_page(*cur[:4]), *cur[4:8], font, [to_page(*c) for c in cur[8]]))
            cur = None

        for i in range(n):
            code = C.FPDFText_GetUnicode(tp.raw, i)
            ch = "\ufffd" if (C.FPDFText_HasUnicodeMapError(tp.raw, i) or 0xD800 <= code <= 0xDFFF) else chr(code) if code else ""
            if ch == "\x02":  # PDFium's marker for a line-end hyphen it joined across the break: keep "word-" / "rest"
                if cur:
                    cur[4] += "-"
                    cur[8].append(cur[8][-1])
                flush()
                line += 1
                pending = False
            elif ch in ("\r", "\n"):
                flush()
                line += ch == "\n"
                pending = False
            elif ch.isspace():
                if C.FPDFText_IsGenerated(tp.raw, i):
                    pending = True
                else:
                    flush()
            elif ch:
                l, b, r, t = tp.get_charbox(i, loose=True)
                if cur and pending and (l - cur[2] > WORD_GAP * (cur[3] - cur[1]) or l < cur[0]):
                    flush()
                pending = False
                if cur is None:
                    cur = [l, b, r, t, ch, 0, line, i, [(l, b, r, t)]]
                else:
                    cur[:4] = [min(cur[0], l), min(cur[1], b), max(cur[2], r), max(cur[3], t)]
                    cur[4] += ch
                    cur[8].append((l, b, r, t))
        flush()
    return out


def _font_name(C, textpage, index):
    flags = ctypes.c_int()
    n = C.FPDFText_GetFontInfo(textpage, index, None, 0, ctypes.byref(flags))
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    C.FPDFText_GetFontInfo(textpage, index, buf, n, ctypes.byref(flags))
    return buf.raw[:n - 1].decode("utf-8", "replace")


def _cut_target(bbox, line_h, blocks):
    """Index of the PDF-text paragraph a single loose text line was cut off: the line lies directly above/below it
    (gap under half a line height) and horizontally within it. Several candidates: the one it overlaps most."""
    if bbox[3] - bbox[1] > 1.5 * line_h:
        return None  # more than one line
    best, best_ov = None, -0.5 * line_h
    for i, b in enumerate(blocks):
        r = b["bbox"]
        if b["label"] != "text" or b["source"] != "text":
            continue
        v_ov = min(r[3], bbox[3]) - max(r[1], bbox[1])  # negative: vertical gap
        if v_ov >= best_ov and _overlap(bbox[0], bbox[2], r[0], r[2]) >= 0.8 * (bbox[2] - bbox[0]):
            best, best_ov = i, v_ov
    return best


def _line_neighbour(w, words, owner):
    """Index of a region-owned PDF word on the same text line as `w` and within a word gap of it, or None."""
    h = w[3] - w[1]
    for j, v in enumerate(words):
        if owner[j] is None:
            continue
        vh = v[3] - v[1]
        same_row = min(w[3], v[3]) - max(w[1], v[1]) >= 0.5 * min(h, vh) and 0.67 <= h / max(vh, 1e-6) <= 1.5
        if same_row and max(v[0] - w[2], w[0] - v[2]) <= 0.6 * max(h, vh):
            return j
    return None


def _word_item(w, zoom):
    """PDF word tuple -> item in page pixels (the shape of an OCR line, plus character boxes)."""
    return {"bbox": [v * zoom for v in w[:4]], "text": w[4], "conf": 1.0, "chars": [[v * zoom for v in c] for c in w[9]]}


def _bad_char(c):
    return c == "\ufffd" or unicodedata.category(c) in ("Co", "Cc", "Cs")


def sanitize_text(text):
    """Replace lone UTF-16 surrogates so UTF-8 encoding never fails on broken PDF CMaps."""
    if not text:
        return text
    return "".join("\ufffd" if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)


def fix_pua(words, pua):
    """Replace private-use characters using the {(font, char): text} map from PaddleOCRStack.pua_map."""
    if not pua:
        return words
    return [(*w[:4], "".join(pua.get((w[8], c), c) for c in w[4]), *w[5:]) if w[8] else w for w in words]


def text_layer_text(words):
    """Text of a region's PDF words (content-stream order), and whether it can be trusted (no broken glyphs,
    mostly letters, no maths)."""
    words = sorted(words, key=lambda w: (w[5], w[6], w[7]))
    if not words:
        return "", False
    text = sanitize_text(" ".join(w[4] for w in words))
    bad = sum(map(_bad_char, text))
    letters = sum(c.isalnum() for c in text)
    ok = bad == 0 and letters / max(len(text.replace(" ", "")), 1) >= 0.5 and len(MATHY.findall(text)) <= 2
    return text, ok


def _hires(pdf_page, zoom):
    """Lazy REC_ZOOM render of a PDF page for recognition crops: returns get() -> (bgr, scale from page pixels).
    Rendered at most once, and only if something on the page is actually recognised."""
    cache = []

    def get():
        if not cache:
            with PDFIUM_LOCK:
                img = pdf_page.render(scale=REC_ZOOM, rev_byteorder=True).to_pil().convert("RGB")
            cache.append(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        return cache[0], REC_ZOOM / zoom
    return get


def open_pdf(path):
    """pypdfium2 document with form fields initialised (so widgets render). Every PDFium call must hold
    PDFIUM_LOCK: the library is not thread-safe and the web app renders and parses from different threads."""
    import pypdfium2 as pdfium
    with PDFIUM_LOCK:
        doc = pdfium.PdfDocument(path)
        doc.init_forms()
    return doc


def page_count(path):
    if Path(path).suffix.lower() != ".pdf":
        return 1
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        try:
            return len(doc)
        finally:
            doc.close()


def load_pages(path, zoom=2.0):
    """Yield (rgb PIL image, pypdfium2 page or None).

    Closes each page after yielding and closes the PDFium document when iteration ends or aborts.
    Callers that need to retain `pdf_page` objects across calls should open the document with `open_pdf()`.
    """
    from PIL import Image
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        with Image.open(path) as im:
            yield im.convert("RGB"), None
        return
    doc = open_pdf(path)
    try:
        for i in range(len(doc)):
            with PDFIUM_LOCK:
                page = doc[i]
                img = page.render(scale=zoom, rev_byteorder=True).to_pil().convert("RGB")
            try:
                yield img, page
            finally:
                with PDFIUM_LOCK:
                    page.close()
    finally:
        with PDFIUM_LOCK:
            doc.close()
