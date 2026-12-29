"""doc-parse-lite web app (PP-DocLayoutV4 + PP-OCRv6_small + LynxTSR on CPU ONNX Runtime)."""
import argparse
from contextlib import asynccontextmanager
import io
import json
import queue
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .engine import PDFIUM_LOCK, PaddleOCRStack, load_pages, open_pdf, page_count
from .markdown import document_markdown
from .marks import mark_markdown, ocr_items_for_page
from .onnx_cpu import active_provider_label

STATIC = Path(__file__).resolve().parent / "static"
SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
DOCS = {}
BATCHES = {}
ENGINE = {"status": "loading", "error": None}
LOCK = threading.Lock()
MODES = [["auto", "Auto", "Use trustworthy PDF text per region; OCR the rest (tables, images, broken text)"],
         ["ocr", "OCR", "Layout + text detection + recognition on every page"]]


def load_engine(args):
    try:
        ENGINE.update(stack=PaddleOCRStack(cpu_threads=args.cpu_threads, table_model=args.table_model,
                                           chart_type_mode=args.chart_type_mode,
                                           models_dir=args.models_dir),
                      status="ready")
    except Exception as e:
        ENGINE.update(status="error", error=str(e))


def _safe_rel(name):
    """Client-supplied relative path ("sub/a.pdf") reduced to safe parts (no drive, no '..')."""
    parts = [p for p in PurePosixPath((name or "").replace("\\", "/")).parts if p not in ("", ".", "..", "/") and ":" not in p]
    return Path(*parts) if parts else Path("document")


def _safe_download_header(filename: str) -> str:
    """Build a header-injection-safe Content-Disposition attachment header."""
    cleaned = re.sub(r'[\r\n\x00-\x1f\x7f"\\]', "_", filename or "document")
    ascii_name = cleaned.encode("ascii", errors="replace").decode("ascii").replace("?", "_") or "document"
    encoded = quote(cleaned, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}"


def _open_uploaded_pages(path: Path, zoom: float = 2.0):
    """Render pages for the interactive viewer while keeping PdfDocument alive for text-layer calls."""
    from PIL import Image

    if path.suffix.lower() != ".pdf":
        with Image.open(path) as im:
            return None, [(im.convert("RGB"), None)]
    doc = open_pdf(path)
    pages = []
    try:
        for i in range(len(doc)):
            with PDFIUM_LOCK:
                page = doc[i]
                img = page.render(scale=zoom, rev_byteorder=True).to_pil().convert("RGB")
            pages.append((img, page))
        return doc, pages
    except Exception:
        with PDFIUM_LOCK:
            doc.close()
        raise


def _provider_short(providers: list[str]) -> str:
    if not providers:
        return "CPU"
    first = providers[0]
    if "Dml" in first:
        return "DML"
    if "CUDA" in first:
        return "CUDA"
    return "CPU"


def run_batch(job):
    """Parse every file of a batch job into <out>/<relative path>.md. Takes the engine lock per page so the
    single-document view stays usable while a batch runs."""
    job["status"] = "running"
    out = Path(job["out"])
    for it in job["files"]:
        if job["cancel"]:
            it["status"] = "cancelled"
            continue
        it["status"], t = "parsing", time.time()
        try:
            it["pages"] = page_count(it["path"])
            pages = []
            ocr_words = {}
            use_text = job["mode"] == "auto"
            for i, (img, pdf_page) in enumerate(load_pages(it["path"]), 1):
                if job["cancel"]:
                    raise RuntimeError("cancelled")
                with LOCK:
                    r = ENGINE["stack"].parse_page(img, pdf_page, use_text_layer=use_text)
                pages.append((i, r.blocks))
                if r.ocr_lines:
                    ocr_words[i] = ocr_items_for_page(r.ocr_lines, it["path"], zoom=r.zoom, page=i)
                it["done"] += 1
            dest = (out / it["name"]).with_suffix(".md")
            dest.parent.mkdir(parents=True, exist_ok=True)
            md = document_markdown(pages, source=Path(it["name"]).name)
            if job.get("marks", True):
                md = mark_markdown(
                    it["path"],
                    md,
                    pages=[p for p, _ in pages],
                    ocr_words=ocr_words,
                    mode="auto" if use_text else "image",
                )
            dest.write_bytes(md.encode("utf-8", errors="replace"))
            it["status"] = "done"
        except Exception as e:
            it["status"], it["error"] = ("cancelled", None) if job["cancel"] else ("failed", str(e))
        it["seconds"] = round(time.time() - t, 1)
    job["status"] = "cancelled" if job["cancel"] else "done"


def _public(job):
    return {"id": job["id"], "status": job["status"], "out": job["out"], "mode": job["mode"],
            "files": [{k: v for k, v in it.items() if k != "path"} for it in job["files"]]}


def create_app(args):
    @asynccontextmanager
    async def lifespan(_app):
        yield
        for doc in list(DOCS.values()):
            pdf_doc = doc.get("pdf_doc")
            if pdf_doc is not None:
                with PDFIUM_LOCK:
                    try:
                        pdf_doc.close()
                    except Exception:
                        pass
                doc["pdf_doc"] = None

    app = FastAPI(lifespan=lifespan)
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else Path.cwd() / "output"
    provider_label = active_provider_label()
    default_short = "DML" if provider_label.startswith("DirectML") else "CPU"
    default_devices = {"layout": default_short, "det": default_short, "rec": default_short}

    def doc_or_404(doc_id, n=None):
        doc = DOCS.get(doc_id)
        if not doc or (n is not None and not 1 <= n <= len(doc["pages"])):
            raise HTTPException(404, "Not found")
        return doc

    @app.get("/api/health")
    def health():
        stack = ENGINE.get("stack")
        providers = stack.session_providers() if stack is not None else {}
        if providers:
            devices = {name: _provider_short(provs) for name, provs in providers.items()}
            active_labels = []
            for label in devices.values():
                if label not in active_labels:
                    active_labels.append(label)
            runtime_label = " + ".join(active_labels)
        else:
            devices = default_devices
            runtime_label = provider_label
        chart_loaded = stack.chart_classifier is not None if stack is not None else (args.chart_type_mode != "off")
        chart_desc = args.chart_type_mode if chart_loaded else "off (model missing)"
        return {"status": ENGINE["status"], "error": ENGINE["error"], "devices": devices, "providers": providers,
                "modes": MODES, "batch": True,
                "chart_type_mode": args.chart_type_mode,
                "marks": not args.no_marks,
                "engine": f"{runtime_label} ONNX Runtime (FP32) · PP-DocLayoutV4 · PP-OCRv6 small det/rec · "
                          f"tables: {args.table_model} · chart type mode: {chart_desc}"
                          f"{' · marks: shrike (text + OCR)' if not args.no_marks else ''}"}

    @app.post("/api/documents")
    async def upload(file: UploadFile = File(...)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}:
            raise HTTPException(400, "Unsupported file type")
        doc_id = uuid.uuid4().hex[:12]
        path = work_dir / "uploads" / f"{doc_id}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(await file.read())
        try:
            pdf_doc, pages = _open_uploaded_pages(path)
        except Exception as e:
            raise HTTPException(400, f"Could not read file: {e}")
        DOCS[doc_id] = {"name": file.filename, "path": path, "pdf_doc": pdf_doc, "pages": pages, "results": {},
                        "ocr_words": {}}
        return {"id": doc_id, "name": file.filename, "pages": len(pages), "sizes": [list(p[0].size) for p in pages]}

    @app.get("/api/documents/{doc_id}/pages/{n}.png")
    def page_image(doc_id: str, n: int):
        buf = io.BytesIO()
        doc_or_404(doc_id, n)["pages"][n - 1][0].save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/documents/{doc_id}/pages/{n}/parse")
    def parse(doc_id: str, n: int, mode: str = "auto"):
        doc = doc_or_404(doc_id, n)
        if ENGINE["status"] != "ready":
            raise HTTPException(503, "Engine is not ready")
        events = queue.Queue()

        def work():
            with LOCK:
                try:
                    image, pdf_page = doc["pages"][n - 1]
                    t = time.time()
                    r = ENGINE["stack"].parse_page(image, pdf_page, use_text_layer=mode == "auto",
                                                   on_event=lambda kind, data: events.put({"type": kind, **data}))
                    ocr_items = ocr_items_for_page(r.ocr_lines, doc.get("path"), zoom=r.zoom, page=n)
                    doc.setdefault("ocr_words", {})[n] = ocr_items
                    md = r.markdown
                    if not args.no_marks:
                        md = mark_markdown(
                            doc.get("path"),
                            md,
                            pages=[n],
                            ocr_words={n: ocr_items},
                            mode="auto" if mode == "auto" else "image",
                        )
                    timings = {k: v for k, v in r.timings.items() if k != "total"}
                    payload = {"page": n, "markdown": md, "blocks": r.blocks, "warnings": [],
                               "seconds": round(time.time() - t, 1), "timings": timings, "counts": r.counts}
                    doc["results"][n] = payload
                    events.put({"type": "done", "result": payload})
                except Exception as e:
                    events.put({"type": "error", "message": str(e)})

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while True:
                ev = events.get()
                yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
                if ev["type"] in ("done", "error"):
                    break

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/documents/{doc_id}/export.md")
    def export(doc_id: str):
        doc = doc_or_404(doc_id)
        pages = [(k, doc["results"][k]["blocks"]) for k in sorted(doc["results"])]
        name = Path(doc["name"] or "document").stem + ".md"
        md = document_markdown(pages, source=doc["name"] or None, page_count=len(doc["pages"]))
        if not args.no_marks and pages:
            page_nums = [p for p, _ in pages]
            ocr_map = {p: doc.get("ocr_words", {}).get(p, []) for p in page_nums}
            md = mark_markdown(doc.get("path"), md, pages=page_nums, ocr_words=ocr_map, mode="auto")
        return Response(md, media_type="text/markdown",
                        headers={"Content-Disposition": _safe_download_header(name)})

    @app.post("/api/batch")
    async def batch_start(files: list[UploadFile] = File(...), mode: str = Form("auto"), out_dir: str = Form("")):
        if ENGINE["status"] != "ready":
            raise HTTPException(503, "Engine is not ready")
        out = Path(out_dir.strip().strip('"')) if out_dir.strip() else work_dir / "batch" / time.strftime("%Y%m%d-%H%M%S")
        out = out if out.is_absolute() else work_dir / out
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise HTTPException(400, f"Cannot create output folder: {e}")
        job_id = uuid.uuid4().hex[:12]
        src, items, seen = work_dir / "uploads" / f"batch_{job_id}", [], set()
        for f in files:
            rel = _safe_rel(f.filename)
            if rel.suffix.lower() not in SUFFIXES or rel in seen:
                continue
            seen.add(rel)
            path = src / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(await f.read())
            items.append({"name": rel.as_posix(), "path": path, "status": "queued", "pages": 0, "done": 0,
                          "seconds": 0, "error": None})
        if not items:
            raise HTTPException(400, "No PDFs or images in the selection")
        job = {"id": job_id, "status": "queued", "out": str(out.resolve()), "mode": mode,
               "marks": not args.no_marks, "files": items, "cancel": False}
        BATCHES[job_id] = job
        threading.Thread(target=run_batch, args=(job,), daemon=True).start()
        return _public(job)

    def batch_or_404(job_id):
        if job_id not in BATCHES:
            raise HTTPException(404, "Not found")
        return BATCHES[job_id]

    @app.get("/api/batch/{job_id}")
    def batch_status(job_id: str):
        return _public(batch_or_404(job_id))

    @app.post("/api/batch/{job_id}/cancel")
    def batch_cancel(job_id: str):
        batch_or_404(job_id)["cancel"] = True
        return {"ok": True}

    @app.get("/api/batch/{job_id}/download.zip")
    def batch_zip(job_id: str):
        job = batch_or_404(job_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for it in job["files"]:
                md = (Path(job["out"]) / it["name"]).with_suffix(".md")
                if it["status"] == "done" and md.exists():
                    z.write(md, Path(it["name"]).with_suffix(".md").as_posix())
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="markdown-{job_id}.zip"'})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--table-model", choices=["lynx", "rules"], default="lynx")
    ap.add_argument("--chart-type-mode", choices=["off", "metadata"], default="metadata")
    ap.add_argument("--no-marks", action="store_true",
                    help="disable born-digital PDF strikeout/underline restoration (shrike)")
    ap.add_argument("--models-dir", type=Path, default=None,
                    help="model root directory (defaults to DOC_PARSE_LITE_MODELS_DIR, local models/, or user cache)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="directory for uploads and default batch outputs (defaults to ./output)")
    ap.add_argument("--port", type=int, default=7863)
    args = ap.parse_args()
    threading.Thread(target=load_engine, args=(args,), daemon=True).start()
    print(f"Open http://127.0.0.1:{args.port}")
    uvicorn.run(create_app(args), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
