"""doc-parse-lite CLI (PP-DocLayoutV4 + PP-OCRv6_small on CPU ONNX Runtime) -> Markdown (+ JSON).

Inputs can be files or directories (all PDFs/images inside; --recursive for subfolders, mirrored in --out)."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from .engine import PaddleOCRStack, load_pages
from .markdown import document_markdown
from .marks import mark_markdown, ocr_items_for_page

SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def collect(inputs, recursive):
    """(file, path relative to its input root) for every supported file; directories are expanded."""
    out = []
    for p in inputs:
        if p.is_dir():
            files = p.rglob("*") if recursive else p.glob("*")
            out += [(f, f.relative_to(p)) for f in sorted(files) if f.is_file() and f.suffix.lower() in SUFFIXES]
        elif p.is_file():
            out.append((p, Path(p.name)))
        else:
            print(f"skipping {p}: not found")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="PDF/image files and/or directories")
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--models-dir", type=Path, default=None,
                    help="model root directory (defaults to DOC_PARSE_LITE_MODELS_DIR, local models/, or user cache)")
    ap.add_argument("--recursive", "-r", action="store_true", help="include subdirectories of input directories")
    ap.add_argument("--md-only", action="store_true", help="write only .md files (no .json)")
    ap.add_argument("--skip-existing", action="store_true", help="skip inputs whose .md already exists in --out")
    ap.add_argument("--cpu-threads", type=int, default=0, help="ONNX Runtime intra-op threads per model (0: automatic)")
    ap.add_argument("--ocr-only", action="store_true",
                    help="recognise everything from pixels; by default trustworthy PDF text is used where possible")
    ap.add_argument("--table-model", choices=["lynx", "rules"], default="lynx")
    ap.add_argument("--chart-type-mode", choices=["off", "metadata"], default="metadata",
                    help="off: skip chart classification; metadata: classify charts for JSON/Markdown labels")
    ap.add_argument("--no-marks", action="store_true",
                    help="disable born-digital PDF strikeout/underline restoration (shrike)")
    a = ap.parse_args(argv)
    jobs = collect(a.inputs, a.recursive)
    if a.skip_existing:
        jobs = [(f, rel) for f, rel in jobs if not (a.out / rel).with_suffix(".md").exists()]
    if not jobs:
        print("nothing to do")
        return
    t = time.time()
    stack = PaddleOCRStack(cpu_threads=a.cpu_threads, table_model=a.table_model,
                           chart_type_mode=a.chart_type_mode, models_dir=a.models_dir)
    print(f"models compiled in {time.time() - t:.1f}s {stack.compile_s}")
    t, pages, failed = time.time(), 0, []
    for n, (f, rel) in enumerate(jobs, 1):
        dest = (a.out / rel).with_suffix(".md")
        try:
            docs = []
            ocr_words = {}
            for i, (img, pdf_page) in enumerate(load_pages(f), 1):
                r = stack.parse_page(img, pdf_page, use_text_layer=not a.ocr_only)
                print(f"[{n}/{len(jobs)}] {rel} p{i}: {r.timings['total']}s {r.counts}", flush=True)
                docs.append({"page": i, "markdown": r.markdown, "blocks": r.blocks, "timings": r.timings, "counts": r.counts})
                if r.ocr_lines:
                    ocr_words[i] = ocr_items_for_page(r.ocr_lines, f, zoom=r.zoom, page=i)
            dest.parent.mkdir(parents=True, exist_ok=True)
            md = document_markdown([(d["page"], d["blocks"]) for d in docs], source=f.name)
            if not a.no_marks:
                md = mark_markdown(
                    f,
                    md,
                    pages=[d["page"] for d in docs],
                    ocr_words=ocr_words,
                    mode="image" if a.ocr_only else "auto",
                )
            dest.write_bytes(md.encode("utf-8", errors="replace"))
            if not a.md_only:
                dest.with_suffix(".json").write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
            pages += len(docs)
        except Exception as e:  # one broken file shouldn't stop the batch
            failed.append(str(rel))
            print(f"[{n}/{len(jobs)}] {rel} FAILED: {e}")
            traceback.print_exc()
    print(f"done: {len(jobs) - len(failed)}/{len(jobs)} files, {pages} pages in {time.time() - t:.1f}s -> {a.out}")
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
