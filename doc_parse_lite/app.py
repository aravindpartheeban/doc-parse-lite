"""doc-parse-lite web app (PP-DocLayoutV4 + PP-OCRv6_small + LynxTSR on CPU ONNX Runtime)."""
import argparse
import io
import json
import queue
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .engine import PaddleOCRStack, load_pages, page_count
from .markdown import document_markdown
from .marks import mark_markdown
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
            for i, (img, pdf_page) in enumerate(load_pages(it["path"]), 1):
                if job["cancel"]:
                    raise RuntimeError("cancelled")
                with LOCK:
                    pages.append((i, ENGINE["stack"].parse_page(img, pdf_page, use_text_layer=job["mode"] == "auto").blocks))
                it["done"] += 1
            dest = (out / it["name"]).with_suffix(".md")
            dest.parent.mkdir(parents=True, exist_ok=True)
            md = document_markdown(pages, source=Path(it["name"]).name)
            if job.get("marks", True):
                md = mark_markdown(it["path"], md)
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
    app = FastAPI()
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else Path.cwd() / "output"
    provider_label = active_provider_label()
    device_short = "DML" if provider_label.startswith("DirectML") else "CPU"
    devices = {"layout": device_short, "det": device_short, "rec": device_short}

    def doc_or_404(doc_id, n=None):
        doc = DOCS.get(doc_id)
        if not doc or (n is not None and not 1 <= n <= len(doc["pages"])):
            raise HTTPException(404, "Not found")
        return doc

    @app.get("/api/health")
    def health():
        return {"status": ENGINE["status"], "error": ENGINE["error"], "devices": devices, "modes": MODES, "batch": True,
                "chart_type_mode": args.chart_type_mode,
                "marks": not args.no_marks,
                "engine": f"{provider_label} ONNX Runtime (FP32) · PP-DocLayoutV4 · PP-OCRv6 small det/rec · "
                          f"tables: {args.table_model} · chart type mode: {args.chart_type_mode}"
                          f"{' · marks: shrike' if not args.no_marks else ''}"}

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
            pages = list(load_pages(path))
        except Exception as e:
            raise HTTPException(400, f"Could not read file: {e}")
        DOCS[doc_id] = {"name": file.filename, "path": path, "pages": pages, "results": {}}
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
                    md = r.markdown
                    if not args.no_marks:
                        md = mark_markdown(doc.get("path"), md, pages=[n])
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
            md = mark_markdown(doc.get("path"), md, pages=[p for p, _ in pages])
        return Response(md, media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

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
