# doc-parse-lite

CPU-first document extraction that converts PDFs and images into structured Markdown and JSON (layout labels, bounding boxes, tables, and chart metadata).

All inference runs on **ONNX Runtime** — `CPUExecutionProvider` by default, or **DirectML GPU (`DmlExecutionProvider`)** automatically when you install `onnxruntime-directml` on Windows. PDF rendering and text-layer extraction use `pypdfium2`. All model weights (including `shrike` for strikeout/underline restoration) are **bundled inside the wheel**—no separate model download or setup needed.

## Features

- **All-in-one wheel** — includes PP-DocLayoutV4, PP-OCRv6 small det/rec, fine-tuned LynxTSR 768×768, the chart-type classifier, and `shrike` (Apache-2.0) ready to use offline right after install.
- **CPU & DirectML GPU** — works with standard `onnxruntime` (CPU) or `onnxruntime-directml` (Windows GPU, auto-detected across all models including LynxTSR).
- **Hybrid PDF + OCR pipeline** — uses trustworthy PDF text per layout region and falls back to OCR where text is missing, scanned, or corrupted (`--ocr-only` forces full OCR).
- **Strikeout & underline restoration** — restores `~~struck~~` and `<u>underlined</u>` spans from born-digital PDF vector geometry via bundled `shrike` (~50–100 ms/page, no Tesseract required; disable with `--no-marks`).
- **Table structure extraction** — fine-tuned 768×768 LynxTSR cell/span recognition (still compatible with official 488×488 LynxTSR 0.2.0 weights), native HTML `<table>` preservation for merged cells (`rowspan`/`colspan`), and deterministic rule-based fallback (`--table-model rules`).
- **Universal Markdown output** — preserves `header`, `footer`, `number`, `aside_text`, and `header_image`/`footer_image` in reading order without swallowing them into body prose, keeps footnotes inline as `> Note: ...`, avoids lexical chart-number deletion, and generalizes table header detection beyond numeric/financial tables.
- **Chart classification** — classifies chart regions for JSON metadata and Markdown markers (`metadata`, default) or can be disabled (`off`).
- **Four interfaces** — Python SDK, CLI, local web app (minimal home page, resizable panels, collapsible page preview), and local MCP server (`stdio`, `streamable-http`, `sse`).

## Benchmarks (ParseBench-2, no Charts)

Evaluated locally across all 12 non-chart subsets of [ParseBench-2](https://github.com/run-llama/ParseBench) (`3,748` scored cases; `charts` excluded because `doc-parse-lite` does not use a chart-to-data VLM). Every comparison row below is recomputed from ParseBench's `leaderboard-v2.csv` as the unweighted mean of the same 5 dimensions (`Text`, `Formatting`, `Tables`, `Visual_Grounding`, `Forms`).

| Parser | Category | 5-Dim Mean | Text | Formatting | Tables | Layout | Forms | Cost / page |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Databricks AI Parse | Document Parser | 81.16 | 79.36 | 79.32 | 81.34 | 85.80 | 80.00 | 0.438¢ |
| Azure Document Intelligence | Document Parser | 80.24 | 80.05 | 77.81 | 77.59 | 82.52 | 83.23 | 1.000¢ |
| AWS Textract | Document Parser | 78.93 | 73.82 | 76.75 | 80.88 | 83.18 | 80.01 | 1.500¢ |
| PaddleOCR-VL 1.8 | Open Weight | 77.17 | 77.31 | 79.60 | 80.77 | 72.90 | 75.26 | — |
| **doc-parse-lite v0.2.0** | **Local ONNX (~127 MiB)** | **76.52** | **71.15** | **85.16** | **67.61** | **84.22** | **74.45** | **$0** |
| Gemini 3.1 Flash-Lite | Vision Model | 74.67 | 84.15 | 79.30 | 79.86 | 50.03 | 80.01 | 0.389¢ |
| doc-parse-lite v0.1.0 | Local ONNX (127 MiB) | 73.33 | 63.37 | 84.65 | 60.58 | 84.16 | 73.89 | $0 |

> [!NOTE]
> `doc-parse-lite v0.2.0` ran on DirectML (AMD Radeon RX 7600, `0.89s/case` average across `3,749` cases / `0` failures; `3,748` scored because `text/text_sparse__anex` is skipped by the scorer) with `chart_type_mode="off"`, the fine-tuned 768×768 LynxTSR weights, updated Markdown/engine rules, and `shrike` underline/strikethrough restoration (`mode="text"`). Compared to `v0.1.0`: `text` **63.37 → 71.15 (+7.79)**, `tables` **60.58 → 67.61 (+7.03)** (`dense_tables` **45.09 → 63.80**, `complex_table_headers` **47.63 → 61.54**), `formatting` **84.65 → 85.16 (+0.51)**, `forms` **73.89 → 74.45 (+0.56)**, `layout` **84.16 → 84.22 (+0.06)**, and 5-dim mean **73.33 → 76.52 (+3.19)**. Scanned `strikeout`/`underline` pages without an embedded text layer passed through unmarked because `pytesseract` was not installed in the eval environment.

## Requirements

- Python `>=3.11`

## Installation

Install directly from the [v0.2.0 Release](https://github.com/aravindpartheeban/doc-parse-lite/releases/tag/v0.2.0) (~127 MiB wheel, models included):

```bash
# Core SDK and CLI
pip install "https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl"

# With local web app
pip install "doc-parse-lite[app] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl"

# With local MCP server
pip install "doc-parse-lite[mcp] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl"

# Everything (SDK + CLI + Web App + MCP Server)
pip install "doc-parse-lite[all] @ https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl"
```

*(Works identically with `uv pip install ...` or `uv tool install ...`.)*

To enable **DirectML GPU acceleration on Windows**, replace `onnxruntime` with `onnxruntime-directml` in the same environment (all models, including PP-DocLayoutV4 and LynxTSR, auto-switch to `DmlExecutionProvider`):

```bash
pip uninstall -y onnxruntime && pip install onnxruntime-directml
```

If you downloaded the `.whl` file locally:

```bash
pip install "doc_parse_lite-0.2.0-py3-none-any.whl[all]"
```

> [!NOTE]
> For fully air-gapped machines without PyPI access, pre-download Python dependencies into a wheelhouse on a matching OS and Python 3.11 machine (`pip download -d wheelhouse "doc_parse_lite-0.2.0-py3-none-any.whl[all]"`) and install with `pip install --no-index --find-links wheelhouse doc_parse_lite-0.2.0-py3-none-any.whl[all]`.

## Usage

Supported input formats: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, `.bmp`.

### Python SDK

```python
from doc_parse_lite import PaddleOCRStack, document_markdown, load_pages, mark_markdown

stack = PaddleOCRStack()  # uses bundled models automatically (CPU or DirectML)
pages = [
    (i, stack.parse_page(img, pdf_page, use_text_layer=True).blocks)
    for i, (img, pdf_page) in enumerate(load_pages("report.pdf"), 1)
]
markdown = document_markdown(pages, source="report.pdf")
markdown = mark_markdown("report.pdf", markdown)  # restores ~~strike~~ and <u>underline</u>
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
| `--no-marks` | off | Disable born-digital PDF strikeout/underline restoration (`shrike`) |

### Web App

Requires the `app` extra (or `all`):

```bash
doc-parse-lite-app
```

Open `http://127.0.0.1:7863` to inspect documents with linked bounding-box overlays, resizable panels, a collapsible page preview sidebar, and cancellable batch jobs with ZIP export. Supports `--port`, `--work-dir`, `--cpu-threads`, `--table-model`, `--chart-type-mode`, `--no-marks`, and `--models-dir`.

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
| `models/lynxtsr` | Fine-tuned LynxTSR 768×768 FP32 | Table structure (`eyes_splitter.onnx`, `head.onnx`) |
| `models/chart-type-class` | Chart classifier | Chart-family classification |

You can override the bundled weights at any time with `--models-dir <path>`, `models_dir=<path>`, or `DOC_PARSE_LITE_MODELS_DIR=<path>`.

> [!NOTE]
> `LynxTableStructure` auto-detects docTR NCHW float32 ONNX exports (such as the bundled fine-tuned 768×768 weights) and loads them directly via ONNX Runtime, while keeping fallback support for official `lynxtsr==0.2.0` 488×488 uint8 weights (SHA-256 verified by `TableReader`). Review all model and dependency licenses before redistributing the wheel.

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
