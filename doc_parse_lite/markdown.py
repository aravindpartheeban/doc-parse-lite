"""Markdown output, laid out so that section- and table-aware chunkers need only line-level rules.

- A document starts with YAML front matter (`source`, `pages`, `title`); `<!-- page: N -->` opens every page.
- Headings are the only section boundaries: `#` document title (consecutive titles joined with a space; another `#`
  only where a new non-repeated title starts a new part), `##` section (`paragraph_title`), `###` caption of a
  figure, chart or table (`figure_title`).
- Blocks are separated by one blank line and never contain one; paragraphs are single lines (display formulas and
  algorithm/code blocks preserve internal newlines).
- Margin/running labels (`header`, `footer`, `number`, `aside_text`) are preserved in reading order and kept
  distinct from body prose so paragraph-continuation joining never swallows them. Image labels (`image`, `seal`,
  `header_image`, `footer_image`) emit `<!-- image -->`.
- A table is `<!-- table -->` (or `<!-- table: key-value -->` for flat headerless two-column tables) followed by a
  pipe table when flat, or the native HTML `<table>` when it uses `rowspan`/`colspan` so merged-cell semantics are
  preserved.
- A chart is `<!-- chart -->` / `<!-- chart: TYPE -->` (classifier label when confident) followed by its table(s)
  and one line with the rest of its text.
- Footnotes stay in reading order as `> Note: ...`.
- Page furniture (a title, margin block, or short text line at the same place on most pages) is written normally the
  first time and as `<!-- furniture: TEXT -->` on later pages: nothing is lost, and it no longer adds headings.
- A paragraph cut by a column or page break (no closing punctuation, next one starts in lower case) is joined.
The blocks (JSON, web preview) are not changed; this only decides how they are written out.
"""
import json
import re
from html.parser import HTMLParser

from .engine import CHART, CHART_TYPE_MIN_CONFIDENCE, CHART_VALUE, IMAGE_LABELS, MARGIN_LABELS, _same_column

TABLE_HTML = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
NOTE_LABELS = {"footnote"}
RAW_NEWLINE_LABELS = {"display_formula", "algorithm"}
OBJECTS = ("table", "chart", "image")
FURNITURE_WORDS = 12  # longer text repeated on every page is content (template disclaimers), not furniture
OPEN_END = re.compile(r"[^.!?:;…\"'”’]$")  # a paragraph ending like this may continue in the next block
# the next block continues it if it starts with a lower-case word (not "b) ..." list items or "n/a" cells), and the
# open paragraph is sentence-length (not a KPI tile like "$8.4B" or a label like "Fonds")
CONTINUES = re.compile(r"[^\W\d_]+(?:[\s,;.]|$)", re.U)
CONTINUE_WORDS = 8
YEAR = re.compile(r"(19|20)\d\d")
DATE = re.compile(r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[ \-][A-Za-z]{3,9}[ \-]\d{2,4}")  # 30/09/2026, 30-Sep-26


def page_markdown(blocks):
    """Markdown of one page (web preview, per-page JSON): no front matter or page marker."""
    return _render([(None, blocks)])


def document_markdown(pages, source=None, page_count=None):
    """Markdown of a document. pages: [(page number, blocks)] in order (a subset of the document's pages is fine)."""
    return _render(pages, front={"source": source, "pages": page_count or len(pages)})


def _render(pages, front=None):
    doc = [(n, _units(blocks)) for n, blocks in pages]
    _mark_furniture([units for _, units in doc])
    for _, units in doc:
        _bind_captions(units)
    title = _titles([u for _, units in doc for u in units])
    _join_continuations([units for _, units in doc])
    out = []
    if front is not None:
        meta = {k: v for k, v in {**front, "title": title}.items() if v}
        out.append("---\n" + "".join(f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in meta.items()) + "---")
    for n, units in doc:
        if n is not None:
            out.append(f"<!-- page: {n} -->")
        out += [p for u in units for p in _write(u)]
    return "\n\n".join(out) + ("\n" if front is not None else "")


def _flat(text):
    return " ".join(text.split())


def _units(blocks):
    """Blocks -> writable units ({kind, text, bbox, block}) in reading order."""
    units = []
    kinds = {"doc_title": "title", "paragraph_title": "h2", "figure_title": "h3", "display_formula": "formula",
             "algorithm": "algorithm"}
    for b in blocks:
        label, content = b["label"], b["content"].strip()
        if label == CHART:
            kind = "chart"
        elif label in IMAGE_LABELS:
            kind = "image"
        elif not content:
            continue
        elif label in NOTE_LABELS:
            kind = "note"
            content = _flat(content)
        elif label in MARGIN_LABELS:
            kind = "margin"
            content = _flat(content)
        elif TABLE_HTML.search(content):
            kind = "table"
        else:
            kind = kinds.get(label, "text")
            content = content if label in RAW_NEWLINE_LABELS else _flat(content)
        units.append({"kind": kind, "text": content, "bbox": b["bbox"], "block": b})
    return units


def _mark_furniture(pages):
    """Page furniture: a document title, margin block, or short text line printed at the same place on at least
    half of the pages (2+). The first occurrence is written as usual, the repeats as `<!-- furniture: ... -->`
    comments (kept, but no longer headings or paragraphs). Section headings and long body paragraphs are never
    furniture."""
    groups = []  # [text, bbox of the first occurrence, pages, units]
    for i, units in enumerate(pages):
        for u in units:
            if (u["kind"] not in ("title", "margin")
                    and (u["kind"] != "text" or len(u["text"].split()) > FURNITURE_WORDS)):
                continue
            key, b = u["text"].lower(), u["bbox"]
            tol = max(b[3] - b[1], 10.0)
            g = next((g for g in groups if g[0] == key and abs(g[1][1] - b[1]) <= tol and abs(g[1][0] - b[0]) <= tol), None)
            if g is None:
                groups.append([key, b, {i}, [u]])
            else:
                g[2].add(i)
                g[3].append(u)
    for g in groups:
        if len(g[2]) >= max(2, (len(pages) + 1) // 2):
            for u in g[3][1:]:
                u["kind"] = "furniture"


def _bind_captions(units):
    """A title directly above a table/chart/image (same column, nothing on the page between them) is written right
    before it: blocks the reading order put between the two move before the title (or after the object when they
    lie below it in its column)."""
    i = 0
    while i < len(units):
        t = units[i]
        j = next((k for k in range(i + 1, min(i + 4, len(units))) if units[k]["kind"] in OBJECTS), None)
        if t["kind"] not in ("h2", "h3") or j is None or j == i + 1:
            i += 1
            continue
        o, tb = units[j], t["bbox"]
        ob, h = o["bbox"], tb[3] - tb[1]
        between = units[i + 1:j]
        directly_above = _same_column(tb, ob) and tb[3] <= ob[1] + 0.5 * h and ob[1] - tb[3] <= 3 * h
        inside = lambda u: _same_column(u["bbox"], ob) and u["bbox"][1] >= tb[1] and u["bbox"][3] <= ob[1] + 0.5 * h
        if not directly_above or any(u["kind"] in ("title", "h2") or inside(u) for u in between):
            i += 1
            continue
        below = [u for u in between if _same_column(u["bbox"], ob) and u["bbox"][1] >= ob[3] - 0.5 * h]
        before = [u for u in between if not any(u is v for v in below)]
        units[i:j + 1] = before + [t, o] + below
        i += len(before) + 2


def _titles(units):
    """`doc_title`s -> `#`; consecutive ones (wrapped title lines, title + subtitle) are joined into one heading.
    Repeated running titles are furniture by now (`_mark_furniture`), so a later `#` starts a new part of the file.
    Returns the first title (front matter)."""
    first, cur = None, None
    for u in units:
        if u["kind"] != "title":
            cur = None
        elif cur is not None:
            cur["text"] += " " + u["text"]
            u["kind"] = "drop"
        else:
            u["kind"], cur = "h1", u
            first = first or u
    return first["text"] if first else None


def _join_continuations(pages):
    """Join a paragraph cut by a column or page break into the previous one (across pages too; furniture at the top
    of the next page doesn't stand in between). Margin blocks (headers, footers, numbers, asides) and footnotes
    have their own kinds so they are never swallowed into prose and break cross-page joining."""
    prev = None
    for units in pages:
        keep = []
        for u in units:
            if u["kind"] == "drop":
                continue
            if u["kind"] == "furniture":
                keep.append(u)
                continue
            if (prev is not None and u["kind"] == "text" and prev["kind"] == "text" and OPEN_END.search(prev["text"])
                    and len(prev["text"].split()) >= CONTINUE_WORDS and u["text"][:1].islower()
                    and CONTINUES.match(u["text"])):
                prev["text"] += " " + u["text"]
                continue
            keep.append(u)
            prev = u
        units[:] = keep


def _write(u):
    """Markdown blocks of one unit."""
    kind, text = u["kind"], u["text"]
    if kind in ("h1", "h2", "h3"):
        return [f"{'#' * int(kind[1])} {text}"]
    if kind == "formula":
        return [f"$$\n{text}\n$$"]
    if kind == "note":
        return [f"> Note: {text}"]
    if kind == "image":
        return ["<!-- image -->"]
    if kind == "furniture":
        return [f"<!-- furniture: {text.replace('--', '- -')} -->"]  # "--" can't appear inside an HTML comment
    if kind == "table":
        parts = _parts(text, keep_spanned_html=True)
        tables = [p for p in parts if isinstance(p, tuple)]
        marker = "<!-- table: key-value -->" if len(tables) == 1 and tables[0][1] == "key-value" else "<!-- table -->"
        return _with_marker(marker, parts)
    if kind == "chart":
        ct = u["block"].get("chart_type") or {}
        marker = f"<!-- chart: {ct['label']} -->" if ct.get("confidence", 0) >= CHART_TYPE_MIN_CONFIDENCE else "<!-- chart -->"
        return _with_marker(marker, _parts(text, chart=True, keep_spanned_html=True))
    return [text]


def _with_marker(marker, parts):
    blocks = [p[0] if isinstance(p, tuple) else p for p in parts]
    return [marker + "\n" + blocks[0]] + blocks[1:] if blocks else [marker]


def _parts(content, chart=False, keep_spanned_html=False):
    """Content -> [(table_md_or_html, kind) | text line]: tables in place; chart text pieces are joined with
    ' · ', while non-chart text pieces around tables stay separate paragraphs."""
    out, text = [], []

    def flush():
        if text:
            if chart:
                out.append(" · ".join(text))
            else:
                out.extend(text)
            text.clear()

    pos = 0
    for m in list(TABLE_HTML.finditer(content)) + [None]:
        chunk = content[pos:m.start() if m else len(content)]
        pieces = [_flat(p) for p in chunk.split("\n\n") if p.strip()]
        text += pieces
        if m:
            raw = m.group(0)
            if keep_spanned_html and _has_spans(raw):
                flush()
                out.append((raw, "grid"))
            else:
                table = pipe_table(raw, with_kind=True)
                if table[0]:
                    flush()
                    out.append(table)
            pos = m.end()
    flush()
    return out


def _span(attrs, name):
    try:
        return max(1, int(attrs.get(name) or 1))
    except (ValueError, TypeError):
        return 1


def _has_spans(html):
    class SpanCheck(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.found = False

        def handle_starttag(self, tag, attrs):
            if self.found or tag not in ("td", "th"):
                return
            a = dict(attrs)
            if _span(a, "rowspan") > 1 or _span(a, "colspan") > 1:
                self.found = True

    p = SpanCheck()
    p.feed(html)
    return p.found


def pipe_table(html, with_kind=False):
    """Markdown pipe table for one of our HTML tables, and with_kind: (table, 'key-value' | 'grid').

    The first line is always a header row: the first table row when it reads like one (`_is_header`), else empty
    cells so no data row is mistaken for column names. Text of a cell spanning several columns is repeated across
    them in the header row; elsewhere a spanning cell keeps its text in its top-left position and the rest stay
    empty."""
    class Cells(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.rows, self.cell = [], None

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.rows.append([])
            elif tag in ("td", "th") and self.rows:
                a = dict(attrs)
                self.cell = [[], _span(a, "rowspan"), _span(a, "colspan"), tag == "th"]
                self.rows[-1].append(self.cell)

        def handle_endtag(self, tag):
            if tag in ("td", "th"):
                self.cell = None

        def handle_data(self, data):
            if self.cell is not None:
                self.cell[0].append(data)

    p = Cells()
    p.feed(html)
    grid, first, taken = [], [], set()
    has_th = False
    for r, row in enumerate(p.rows):
        grid.append([])
        c = 0
        for parts, rs, cs, is_th in row:
            while (r, c) in taken:
                c += 1
            for dr in range(rs):
                for dc in range(cs):
                    taken.add((r + dr, c + dc))
            text = " ".join("".join(parts).split()).replace("|", "\\|")
            if r == 0 and is_th and text:
                has_th = True
            for dc in range(cs):
                _put(grid[r], c + dc, text if dc == 0 else "")
                if r == 0:
                    _put(first, c + dc, text)
            c += cs
    for (r, c) in taken:
        if r < len(grid):
            _put(grid[r], c, None)  # cells covered by a rowspan from above
    if not grid or not any(x for row in grid for x in row):
        return ("", "grid") if with_kind else ""
    width = max(len(row) for row in grid)
    rows = [[x or "" for x in row] + [""] * (width - len(row)) for row in grid]
    first = [x or "" for x in first] + [""] * (width - len(first))
    header = _is_header(rows, has_th=has_th)
    head = first if header else [""] * width
    body = rows[1:] if header else rows
    line = lambda cells: "| " + " | ".join(cells) + " |"
    # rows left empty by spans from the row above carry no text in a pipe table
    md = "\n".join([line(head), "|" + "---|" * width] + [line(row) for row in body if any(row)])
    if not with_kind:
        return md
    return md, "key-value" if width == 2 and not header else "grid"


def _is_date_or_year(cell):
    return bool(DATE.fullmatch(cell) or YEAR.fullmatch(cell))


def _data(cell):
    """A cell holding a printed value (12.5%, -0.37, £1,086m) or a date rather than a label; a year alone is a
    column heading as often as a value, so it isn't counted."""
    return bool(CHART_VALUE.match(cell) or DATE.fullmatch(cell)) and not YEAR.fullmatch(cell)


def _is_header(rows, has_th=False):
    """Whether the first row names the columns.

    Honors semantic `<th>` tags when present. Without `<th>`, treats row 0 as a header when it has text and
    doesn't look like a data row (all data cells, or a 2-column label/value row). Pure-text tables (schedules,
    glossaries, descriptions) keep row 0 as their header, and tables whose column headers are labels plus
    dates/years (e.g. `Metric | 30/09/2026 | 30/09/2025`) are also recognized when body rows carry numeric values."""
    head = [c for c in rows[0] if c]
    if not head:
        return False
    if has_th:
        return True
    if len(rows) < 2:
        return False
    width = len(rows[0])
    if all(map(_data, head)):
        return False
    if width == 2 and rows[0][1] and _data(rows[0][1]) and not _data(rows[0][0]):
        return False
    if not any(map(_data, head)):
        return True
    # mixed row 0: allow label + date/year headers when later rows carry non-date numeric amounts
    non_date_data = [c for c in head if _data(c) and not _is_date_or_year(c)]
    if not non_date_data and any(_data(c) and not _is_date_or_year(c) for row in rows[1:] for c in row):
        return True
    return False


def _put(row, c, text):
    """Set row[c] (growing the row with empty cells); None only fills a gap and never overwrites text."""
    while len(row) <= c:
        row.append(None)
    if text is not None:
        row[c] = text
