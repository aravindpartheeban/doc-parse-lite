"""Local MCP server for doc-parse-lite (stdio by default).

Run with:
    python -m doc_parse_lite.mcp_server
or, after installing with the `mcp` extra:
    doc-parse-lite-mcp

All logs and redirected stdout from engine initialization/inference are sent to
stderr so the stdio JSON-RPC stream is never corrupted.
"""
import argparse
import contextlib
import json
import sys
import threading
import time
from pathlib import Path

from .cli import SUFFIXES, collect
from .engine import PaddleOCRStack, load_pages, page_count
from .markdown import document_markdown
from .marks import mark_markdown, ocr_items_for_page
from .onnx_cpu import active_provider_label
from .paths import inspect_models, resolve_models_dir


def parse_page_range(spec: str | None, total: int) -> list[int]:
    """Parse a 1-based page specification like '1', '1-3', or '1,3,5-7'."""
    if total < 1:
        return []
    if spec is None or not spec.strip():
        return list(range(1, total + 1))
    selected: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            start_s, end_s = pieces[0].strip(), pieces[1].strip()
            if not start_s.isdigit() or not end_s.isdigit():
                raise ValueError(f"Invalid page range token: {token!r}")
            start, end = int(start_s), int(end_s)
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range bounds: {token!r}")
            for p in range(start, min(end, total) + 1):
                selected.add(p)
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid page number: {token!r}")
            p = int(token)
            if p < 1 or p > total:
                raise ValueError(f"Page {p} is out of range (1..{total})")
            selected.add(p)
    if not selected:
        raise ValueError(f"No valid pages selected from {spec!r} (document has {total} pages)")
    return sorted(selected)


class _EngineHolder:
    """Thread-safe lazy holder for PaddleOCRStack."""

    def __init__(self, *, cpu_threads=0, table_model="lynx",
                 chart_type_mode="metadata", marks=True, models_dir=None):
        self.config = {
            "cpu_threads": cpu_threads,
            "table_model": table_model,
            "chart_type_mode": chart_type_mode,
            "marks": marks,
            "provider": active_provider_label(),
            "models_dir": str(resolve_models_dir(models_dir)),
        }
        self._models_dir = models_dir
        self._lock = threading.Lock()
        self._stack = None
        self._error = None

    def get(self) -> PaddleOCRStack:
        with self._lock:
            if self._stack is not None:
                return self._stack
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    self._stack = PaddleOCRStack(
                        cpu_threads=self.config["cpu_threads"],
                        table_model=self.config["table_model"],
                        chart_type_mode=self.config["chart_type_mode"],
                        models_dir=self._models_dir,
                    )
                self._error = None
                return self._stack
            except Exception as exc:
                self._error = str(exc)
                raise

    def parse_selected(self, file_path: Path, target_pages: set[int], use_text_layer: bool):
        stack = self.get()
        docs = []
        ocr_words = {}
        with self._lock, contextlib.redirect_stdout(sys.stderr):
            for idx, (img, pdf_page) in enumerate(load_pages(file_path), 1):
                if idx not in target_pages:
                    continue
                res = stack.parse_page(img, pdf_page, use_text_layer=use_text_layer)
                docs.append({
                    "page": idx,
                    "markdown": res.markdown,
                    "blocks": res.blocks,
                    "timings": res.timings,
                    "counts": res.counts,
                })
                if res.ocr_lines:
                    ocr_words[idx] = ocr_items_for_page(res.ocr_lines, file_path, zoom=res.zoom, page=idx)
        return docs, ocr_words

    def status(self) -> dict:
        loaded = self._stack is not None
        return {
            "status": "ready" if loaded else ("error" if self._error else "not_loaded"),
            "error": self._error,
            "config": self.config,
            "compile_s": dict(self._stack.compile_s) if loaded else {},
            "models": inspect_models(self._models_dir),
        }


def _load_server_class():
    """Support both official `mcp` v2 (`MCPServer`) and v1 (`FastMCP`)."""
    try:
        from mcp.server import MCPServer
        return MCPServer
    except ImportError as exc:
        if exc.name not in {"mcp", "mcp.server"}:
            raise
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as exc:
        if exc.name not in {"mcp", "mcp.server", "mcp.server.fastmcp"}:
            raise
        raise RuntimeError(
            "The 'mcp' package is required to run the MCP server. "
            "Install it with: pip install 'doc-parse-lite[mcp]'"
        ) from exc


def _resolve_input_file(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"Unsupported file type {path.suffix!r}. Supported: {sorted(SUFFIXES)}")
    return path


def create_server(holder: _EngineHolder):
    """Build and register tools on an MCP server instance."""
    server_cls = _load_server_class()
    mcp = server_cls("doc-parse-lite")

    @mcp.tool()
    def engine_status() -> dict:
        """Report lazy-load state, compile timings, config, and model file availability."""
        return holder.status()

    @mcp.tool()
    def get_document_info(path: str) -> dict:
        """Return page count and file metadata for a PDF or image without loading OCR models."""
        file_path = _resolve_input_file(path)
        with contextlib.redirect_stdout(sys.stderr):
            total = page_count(file_path)
        return {
            "path": str(file_path),
            "name": file_path.name,
            "size_bytes": file_path.stat().st_size,
            "pages": total,
        }

    @mcp.tool()
    def parse_document(
        path: str,
        pages: str | None = None,
        ocr_only: bool = False,
        include_blocks: bool = False,
        include_timings: bool = False,
        out_path: str | None = None,
    ) -> dict:
        """Parse a PDF or image to Markdown (optionally writing to disk for large documents).

        Args:
            path: Absolute or relative path to a PDF/image file.
            pages: Optional 1-based page range, e.g. "1", "1-3", or "1,3,5-7".
            ocr_only: If True, ignore the PDF text layer and OCR everything from pixels.
            include_blocks: If True, include structured per-page blocks (bounding boxes + HTML).
            include_timings: If True, include per-page timing and count metadata.
            out_path: Optional output Markdown path. When provided, writes UTF-8 Markdown to disk
                and omits the full Markdown text from the response to keep context small.
        """
        file_path = _resolve_input_file(path)
        with contextlib.redirect_stdout(sys.stderr):
            total = page_count(file_path)
        selected = parse_page_range(pages, total)
        t0 = time.time()
        docs, ocr_words = holder.parse_selected(file_path, set(selected), use_text_layer=not ocr_only)
        md = document_markdown([(d["page"], d["blocks"]) for d in docs], source=file_path.name)
        if holder.config["marks"]:
            md = mark_markdown(
                file_path,
                md,
                pages=[d["page"] for d in docs],
                ocr_words=ocr_words,
                mode="image" if ocr_only else "auto",
            )
        elapsed = round(time.time() - t0, 2)

        payload: dict = {
            "path": str(file_path),
            "total_pages": total,
            "parsed_pages": [d["page"] for d in docs],
            "seconds": elapsed,
            "markdown_chars": len(md),
        }
        if out_path:
            dest = Path(out_path).expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(md.encode("utf-8", errors="replace"))
            payload["out_path"] = str(dest)
            if include_blocks:
                json_dest = dest.with_suffix(".json")
                json_dest.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
                payload["json_path"] = str(json_dest)
        else:
            payload["markdown"] = md

        if include_blocks and not out_path:
            payload["blocks"] = {str(d["page"]): d["blocks"] for d in docs}
        if include_timings:
            payload["timings"] = {str(d["page"]): d["timings"] for d in docs}
            payload["counts"] = {str(d["page"]): d["counts"] for d in docs}
        return payload

    @mcp.tool()
    def parse_directory(
        input_dir: str,
        out_dir: str,
        recursive: bool = False,
        ocr_only: bool = False,
        skip_existing: bool = True,
        write_json: bool = False,
    ) -> dict:
        """Batch-convert all PDFs/images in a directory into mirrored Markdown files."""
        src_dir = Path(input_dir).expanduser().resolve()
        if not src_dir.is_dir():
            raise NotADirectoryError(f"Directory not found: {src_dir}")
        dst_dir = Path(out_dir).expanduser().resolve()
        jobs = collect([src_dir], recursive)
        results = []
        done = skipped = failed = total_pages = 0
        t0 = time.time()

        for file_path, rel in jobs:
            dest = (dst_dir / rel).with_suffix(".md")
            if skip_existing and dest.exists():
                skipped += 1
                results.append({"file": rel.as_posix(), "status": "skipped", "out_path": str(dest)})
                continue
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    n_pages = page_count(file_path)
                docs, ocr_words = holder.parse_selected(file_path, set(range(1, n_pages + 1)), use_text_layer=not ocr_only)
                dest.parent.mkdir(parents=True, exist_ok=True)
                md = document_markdown([(d["page"], d["blocks"]) for d in docs], source=file_path.name)
                if holder.config["marks"]:
                    md = mark_markdown(
                        file_path,
                        md,
                        pages=[d["page"] for d in docs],
                        ocr_words=ocr_words,
                        mode="image" if ocr_only else "auto",
                    )
                dest.write_bytes(md.encode("utf-8", errors="replace"))
                if write_json:
                    dest.with_suffix(".json").write_text(
                        json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                done += 1
                total_pages += len(docs)
                results.append({
                    "file": rel.as_posix(),
                    "status": "done",
                    "pages": len(docs),
                    "out_path": str(dest),
                })
            except Exception as exc:
                failed += 1
                results.append({"file": rel.as_posix(), "status": "failed", "error": str(exc)})

        return {
            "input_dir": str(src_dir),
            "out_dir": str(dst_dir),
            "done": done,
            "skipped": skipped,
            "failed": failed,
            "total_pages": total_pages,
            "seconds": round(time.time() - t0, 2),
            "files": results,
        }

    return mcp


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="doc-parse-lite local MCP server")
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="ONNX Runtime intra-op threads per model (0: automatic)")
    ap.add_argument("--table-model", choices=["lynx", "rules"], default="lynx")
    ap.add_argument("--chart-type-mode", choices=["off", "metadata"], default="metadata")
    ap.add_argument("--no-marks", action="store_true",
                    help="disable born-digital PDF strikeout/underline restoration (shrike)")
    ap.add_argument("--models-dir", type=Path, default=None,
                    help="model root directory (defaults to DOC_PARSE_LITE_MODELS_DIR, local models/, or user cache)")
    ap.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio",
                    help="MCP transport (default: stdio)")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    holder = _EngineHolder(
        cpu_threads=args.cpu_threads,
        table_model=args.table_model,
        chart_type_mode=args.chart_type_mode,
        marks=not args.no_marks,
        models_dir=args.models_dir,
    )
    server = create_server(holder)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
