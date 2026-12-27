<div align="center">

<img src="assets/banner.png" alt="doc-parse-lite banner" width="100%">

<br><br>

[![Version](https://img.shields.io/static/v1?label=Release&message=v0.2.0&color=10B981&style=flat&logo=github&logoColor=white)](https://github.com/aravindpartheeban/doc-parse-lite/releases/tag/v0.2.0)
[![Python](https://img.shields.io/static/v1?label=Python&message=3.11%2B&color=3776AB&style=flat&logo=python&logoColor=white)](https://python.org)
[![ONNX Runtime](https://img.shields.io/static/v1?label=Engine&message=ONNX%20Runtime%20CPU%20%7C%20DirectML&color=38BDF8&style=flat&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![Size](https://img.shields.io/static/v1?label=Size&message=~127%20MiB%20Bundled&color=10B981&style=flat&logo=pypi&logoColor=white)](https://github.com/aravindpartheeban/doc-parse-lite)
[![License](https://img.shields.io/static/v1?label=License&message=Apache%202.0&color=64748B&style=flat)](https://github.com/aravindpartheeban/doc-parse-lite/blob/main/LICENSE)

<h3>CPU-First Document Extraction &bull; PDF &amp; Images to Structured Markdown &amp; JSON</h3>

*Zero cloud APIs. Zero usage costs. Runs 100% locally on standard CPU &amp; DirectML hardware.*

[Features](#features) &bull; [Benchmarks](#benchmarks-parsebench-2-no-charts) &bull; [Installation](#installation) &bull; [SDK &amp; CLI](#usage) &bull; [Web App](#web-app) &bull; [MCP Server](#mcp-server) &bull; [Models](#bundled-models)

</div>

---

`doc-parse-lite` converts complex PDFs and scanned images into structured, reading-order Markdown and JSON.

Built as a lightweight alternative to GPU-bound vision pipelines and paid cloud parsers, `doc-parse-lite` packages layout analysis, OCR, table structure recognition, chart classification, and mark restoration into a single **~127 MiB wheel** powered by **ONNX Runtime** (`CPUExecutionProvider` by default, with automatic **DirectML** acceleration on Windows GPUs).

---

## Features

- **Compact, All-in-One Wheel** - Bundles pruned/quantized `PP-DocLayoutV4`, `PP-OCRv6`, fine-tuned `LynxTSR` (768×768), a chart classifier, and `shrike` (strikeout/underline restoration). Works completely offline with zero extra model downloads.
- **Hybrid PDF + OCR Pipeline** - Extracts text directly from native PDF vector layers where available, falling back to local OCR only when pages are scanned, damaged, or corrupted (`--ocr-only` forces full OCR).
- **Formatting Restoration** - Recovers `~~strikethrough~~` and `<u>underline</u>` spans from digital PDF geometry via the integrated `shrike` engine (~50–100 ms/page, no Tesseract required).
- **Fine-Tuned Table Recognition** - Uses fine-tuned 768×768 LynxTSR cell & span recognition to preserve native HTML `<table>` structures, including complex `rowspan` and `colspan` layouts.
- **Universal Markdown & JSON** - Preserves reading order for headers, footers, aside text, footnotes (`> Note: ...`), tables, and chart metadata without swallowing structural components into body prose.
- **Four Native Interfaces** - Accessible via Python SDK, CLI, a local visual Web App, or an MCP server (Model Context Protocol for Claude, Cursor, and Windsurf).

---

## Benchmarks (ParseBench-2, No Charts)

Evaluated across all 12 non-chart subsets of [ParseBench-2](https://github.com/run-llama/ParseBench) (`3,748` scored cases; `charts` excluded because `doc-parse-lite` does not use a chart-to-data VLM).

Scores are recomputed from ParseBench's `leaderboard-v2.csv` as the unweighted mean of 5 core dimensions: `Text`, `Formatting`, `Tables`, `Layout`, and `Forms`.

| Parser | Category | 5-Dim Mean | Text | Formatting | Tables | Layout | Forms | Cost / Page |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Databricks AI Parse** | Cloud Parser | **81.16** | 79.36 | 79.32 | 81.34 | 85.80 | 80.00 | $0.00438 |
| **Azure Document Intelligence** | Cloud Parser | **80.24** | 80.05 | 77.81 | 77.59 | 82.52 | 83.23 | $0.01000 |
| **AWS Textract** | Cloud Parser | **78.93** | 73.82 | 76.75 | 80.88 | 83.18 | 80.01 | $0.01500 |
| **PaddleOCR-VL 1.8** | Open Weight | **77.17** | 77.31 | 79.60 | 80.77 | 72.90 | 75.26 | - |
| **doc-parse-lite v0.2.0** | **Local ONNX (~127 MiB)** | **76.52** | **71.15** | **85.16** | **67.61** | **84.22** | **74.45** | **$0.00** |
| **Gemini 3.1 Flash-Lite** | Vision Model | **74.67** | 84.15 | 79.30 | 79.86 | 50.03 | 80.01 | $0.00389 |
| **doc-parse-lite v0.1.0** | Local ONNX (~127 MiB) | **73.33** | 63.37 | 84.65 | 60.58 | 84.16 | 73.89 | **$0.00** |

> [!NOTE]
> `doc-parse-lite v0.2.0` averages **0.89s/case** on DirectML hardware (AMD Radeon RX 7600) across 3,749 evaluated cases. Compared to `v0.1.0`: overall 5-dim mean rose **+3.19**, table parsing increased **+7.03** (dense tables jumped `45.09 → 63.80`), and text accuracy increased **+7.79** (`63.37 → 71.15`).

---

## Installation

**Requirements:** Python `>=3.11`

Install directly from the [v0.2.0 Release](https://github.com/aravindpartheeban/doc-parse-lite/releases/tag/v0.2.0) (all models pre-bundled):

```bash
# Core SDK & CLI
pip install "[https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl](https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl)"

# With Web App
pip install "doc-parse-lite[app] @ [https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl](https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl)"

# With MCP Server
pip install "doc-parse-lite[mcp] @ [https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl](https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl)"

# Everything (SDK + CLI + App + MCP)
pip install "doc-parse-lite[all] @ [https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl](https://github.com/aravindpartheeban/doc-parse-lite/releases/download/v0.2.0/doc_parse_lite-0.2.0-py3-none-any.whl)"
```

### DirectML GPU Acceleration (Windows)

For automatic GPU routing across all models (`PP-DocLayoutV4`, `LynxTSR`, etc.), swap `onnxruntime` for `onnxruntime-directml`:

```bash
pip uninstall -y onnxruntime && pip install onnxruntime-directml
```

---

## Usage

Supports `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, and `.bmp`.

### Python SDK

```python
from doc_parse_lite import PaddleOCRStack, document_markdown, load_pages, mark_markdown

# Automatically initializes bundled models on CPU or DirectML
stack = PaddleOCRStack()

pages = [
    (i, stack.parse_page(img, pdf_page, use_text_layer=True).blocks)
    for i, (img, pdf_page) in enumerate(load_pages("report.pdf"), 1)
]

# Generate reading-order Markdown
markdown = document_markdown(pages, source="report.pdf")

# Restore formatting annotations (~~strike~~ and <u>underline</u>)
markdown = mark_markdown("report.pdf", markdown)
```

---

### CLI

```bash
# Basic conversion -> outputs report.md and report.json
doc-parse-lite report.pdf

# Force pure OCR (ignores embedded PDF text layers)
doc-parse-lite scanned_doc.pdf --ocr-only --out ./output

# Batch recursive conversion, skipping already processed documents
doc-parse-lite ./pdfs --out ./markdown -r --md-only --skip-existing
```

#### CLI Reference

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--out` | `output` | Target output directory |
| `--models-dir` | *bundled* | Override model directory (or via `DOC_PARSE_LITE_MODELS_DIR`) |
| `-r`, `--recursive` | *off* | Recurse into input subdirectories |
| `--md-only` | *off* | Export `.md` files only (skips `.json`) |
| `--skip-existing` | *off* | Skip files with existing `.md` outputs |
| `--ocr-only` | *off* | Bypass PDF text layers; force OCR across all pages |
| `--cpu-threads` | `0` | ONNX intra-op threads per session (`0` = automatic) |
| `--table-model` | `lynx` | Table recognizer: `lynx` (LynxTSR 768×768) or `rules` |
| `--chart-type-mode` | `metadata` | `metadata` (classify charts for JSON/Markdown) or `off` |
| `--no-marks` | *off* | Disable PDF strikeout/underline geometry recovery (`shrike`) |

---

### Web App

Launch the local interactive visual explorer:

```bash
doc-parse-lite-app
```

Explore documents in your browser (`http://127.0.0.1:7863`) with linked bounding-box overlays, resizable side-by-side Markdown previews, collapsible page navigation, and batch ZIP exports.

---

### MCP Server

Expose local document extraction directly to AI assistants (Claude Desktop, Cursor, Windsurf):

```bash
doc-parse-lite-mcp
```

#### Available Tools

- `engine_status` - Check model loading states, configurations, and runtime environment.
- `get_document_info` - Inspect page count and metadata without loading ONNX models.
- `parse_document` - Convert documents or specific page ranges (e.g., `"1-3, 5"`).
- `parse_directory` - Batch-convert entire directories into mirrored Markdown.

#### Example MCP Client Config

```json
{
  "mcpServers": {
    "doc-parse-lite": {
      "command": "doc-parse-lite-mcp"
    }
  }
}
```

---

## Bundled Models

| Directory | Model / Component | Role |
| :--- | :--- | :--- |
| `models/paddle/layout` | PP-DocLayoutV4 (pruned/quantized) | Segment page regions & determine reading order |
| `models/paddle/det` | PP-OCRv6 small det | High-speed text-line bounding detection |
| `models/paddle/rec` | PP-OCRv6 small rec | Fast text-line character recognition |
| `models/lynxtsr` | LynxTSR 768×768 FP32 | Extract table structure & cell span matrices |
| `models/chart-type-class` | Chart Classifier | Classification of chart families into metadata |

---

## Building From Source

Model weights are excluded via `.gitignore`. To build the wheel locally:

```bash
git clone [https://github.com/aravindpartheeban/doc-parse-lite.git](https://github.com/aravindpartheeban/doc-parse-lite.git)
cd doc-parse-lite

# Copy model weights into doc_parse_lite/models/
pip install build twine
python -m build --wheel
twine check dist/*.whl
```
