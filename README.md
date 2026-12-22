# doc-parse-lite

CPU-first document extraction that converts PDFs and images into structured Markdown and JSON (layout labels, bounding boxes, tables, and chart metadata).

All inference runs on **ONNX Runtime (`CPUExecutionProvider`)** with no GPU, NPU, or PaddlePaddle runtime required. PDF rendering and text-layer extraction use `pypdfium2`. All model weights are **bundled inside the wheel**—no separate model download or setup needed.

## Features

- **All-in-one wheel** — includes PP-DocLayoutV4, PP-OCRv6 small det/rec, LynxTSR 0.2.0, and the chart-type classifier ready to use offline right after install.
- **Hybrid PDF + OCR pipeline** — uses trustworthy PDF text per layout region and falls back to OCR where text is missing, scanned, or corrupted (`--ocr-only` forces full OCR).
- **Table structure extraction** — LynxTSR 0.2.0 cell/span recognition with deterministic rule-based fallback (`--table-model rules`).
- **Chart classification** — classifies chart regions for JSON metadata and Markdown markers (`metadata`, default) or can be disabled (`off`).
- **Four interfaces** — Python SDK, CLI, local web app (minimal home page, resizable panels, collapsible page preview), and local MCP server (`stdio`, `streamable-http`, `sse`).

## Requirements

- Python `>=3.11`

## Installation

Install directly from the [v0.1.0 Release](https://github.com/aravindpartheeban/doc-parse-lite/releases/tag/v0.1.0) (~126 MiB wheel, models included):

```bash
# Core SDK and CLI
pip install "https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.1.0/doc_parse_lite-0.1.0-py3-none-any.whl"

# With local web app
pip install "doc-parse-lite[app] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.1.0/doc_parse_lite-0.1.0-py3-none-any.whl"

# With local MCP server
pip install "doc-parse-lite[mcp] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.1.0/doc_parse_lite-0.1.0-py3-none-any.whl"

# Everything (SDK + CLI + Web App + MCP Server)
pip install "doc-parse-lite[all] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.1.0/doc_parse_lite-0.1.0-py3-none-any.whl"
```

*(Works identically with `uv pip install ...` or `uv tool install ...`.)*

If you downloaded the `.whl` file locally:

```bash
pip install "doc_parse_lite-0.1.0-py3-none-any.whl[all]"
```

> [!NOTE]
> For fully air-gapped machines without PyPI access, pre-download Python dependencies into a wheelhouse on a matching OS and Python 3.11 machine (`pip download -d wheelhouse "doc_parse_lite-0.1.0-py3-none-any.whl[all]"`) and install with `pip install --no-index --find-links wheelhouse doc_parse_lite-0.1.0-py3-none-any.whl[all]`.

## Usage

Supported input formats: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, `.bmp`.

### Python SDK

```python
from doc_parse_lite import PaddleOCRStack, document_markdown, load_pages

stack = PaddleOCRStack()  # uses bundled models automatically
pages = [
    (i, stack.parse_page(img, pdf_page, use_text_layer=True).blocks)
    for i, (img, pdf_page) in enumerate(load_pages("report.pdf"), 1)
]
markdown = document_markdown(pages, source="report.pdf")
```

### CLI

```bash
# Single file -> ./output/report.md and ./output/report.json
doc-parse-lite report.pdf

# Force full OCR (ignore embedded PDF text layer)
doc-parse-lite scan.pdf --ocr-only --out ./output

# Recursive batch conversion (Markdown only, skip existing outputs)
doc-parse-lite ./pdfs --out ./markdown -r --md-only --skip-existing
```

| Flag | Default | Description |
|---|---|---|
| `--out` | `output` | Output directory |
| `--models-dir` | bundled | Override model root directory (also via `DOC_PARSE_LITE_MODELS_DIR`) |
| `-r`, `--recursive` | off | Recurse into input subdirectories |
| `--md-only` | off | Write `.md` files only (skip `.json`) |
| `--skip-existing` | off | Skip inputs whose `.md` output already exists |
| `--ocr-only` | off | Ignore PDF text layer and OCR from rendered pixels |
| `--cpu-threads` | `0` | ONNX Runtime intra-op threads per session (`0` = automatic) |
| `--table-model` | `lynx` | `lynx` (LynxTSR) or `rules` (line-position fallback) |
| `--chart-type-mode` | `metadata` | `metadata` (classify charts for JSON/Markdown labels) or `off` |

### Web App

Requires the `app` extra (or `all`):

```bash
doc-parse-lite-app
```

Open `http://127.0.0.1:7863` to inspect documents with linked bounding-box overlays, resizable panels, a collapsible page preview sidebar, and cancellable batch jobs with ZIP export. Supports `--port`, `--work-dir`, `--cpu-threads`, `--table-model`, `--chart-type-mode`, and `--models-dir`.

### MCP Server

Requires the `mcp` extra (or `all`):

```bash
doc-parse-lite-mcp
```

Default transport is `stdio` (`--transport stdio|streamable-http|sse`). Models load lazily on the first parse call so client handshakes stay fast; inference is serialized with a lock and stdout is redirected to stderr during engine work.

| Tool | Description |
|---|---|
| `engine_status` | Loaded state, compile timings, configuration, and model file status |
| `get_document_info` | Page count and file metadata without loading ONNX models |
| `parse_document` | Parse a document or 1-based page range (e.g. `"1-3,5"`), optionally returning blocks/timings or writing Markdown to `out_path` |
| `parse_directory` | Batch-convert a directory into mirrored Markdown files |

Example MCP client configuration:

```json
{
  "mcpServers": {
    "doc-parse-lite": {
      "command": "doc-parse-lite-mcp"
    }
  }
}
```

## Bundled Models

| Directory | Model | Role |
|---|---|---|
| `models/paddle/layout` | PP-DocLayoutV4 | Layout regions and reading order |
| `models/paddle/det` | PP-OCRv6 small det | Text-line detection |
| `models/paddle/rec` | PP-OCRv6 small rec | Text recognition |
| `models/lynxtsr` | LynxTSR 0.2.0 FP32 | Table structure (`eyes_splitter.onnx`, `head.onnx`) |
| `models/chart-type-class` | Chart classifier | Chart-family classification |

You can override the bundled weights at any time with `--models-dir <path>`, `models_dir=<path>`, or `DOC_PARSE_LITE_MODELS_DIR=<path>`.

> [!NOTE]
> `lynxtsr==0.2.0` verifies the SHA-256 hash of `eyes_splitter.onnx` and `head.onnx` at load time. Review all model and dependency licenses before redistributing the wheel.

## Building from Source

Model weights are excluded from Git history (ignored by `.gitignore`). To build the all-in-one wheel locally, place the `models/` directory inside `doc_parse_lite/models/` first:

```bash
git clone https://github.com/aravindpartheeban/doc-parse-lite.git
cd doc-parse-lite

# Copy model weights matching the layout above into doc_parse_lite/models/
pip install build twine
python -m build --wheel
twine check dist/*.whl
```
