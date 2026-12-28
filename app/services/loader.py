import logging
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

logger = logging.getLogger("uvicorn.error")

# Reject ruled two-column prose layouts whose cells are whole paragraphs rather than tabular data.
MAX_AVG_TABLE_CELL_CHARS = 180


@dataclass
class PageText:
    source: str
    page_number: int
    text: str


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    cleaned = " ".join(part.strip() for part in str(cell).splitlines() if part.strip())
    return cleaned.replace("|", "\\|")


def format_table_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted PDF table rows into a clean GFM Markdown table.

    Drops empty rows and all-empty spacer columns, normalizes multiline cells,
    escapes literal pipes, and returns an empty string for degenerate boxes
    (< 2 rows or < 2 columns) so framed titles/callouts remain normal prose.
    """
    if not rows:
        return ""

    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cleaned = [_clean_cell(cell) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop completely empty spacer columns
    keep_cols = [c for c in range(max_cols) if any(r[c] for r in padded)]
    if len(keep_cols) < 2:
        return ""

    normalized = [[r[c] for c in keep_cols] for r in padded]
    non_empty_cells = [cell for row in normalized for cell in row if cell]
    if non_empty_cells:
        avg_cell_len = sum(len(cell) for cell in non_empty_cells) / len(non_empty_cells)
        if avg_cell_len > MAX_AVG_TABLE_CELL_CHARS:
            return ""

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join("---" for _ in keep_cols) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def _point_in_bbox(cx: float, cy: float, bbox: tuple[float, float, float, float], tol: float = 1.0) -> bool:
    x0, top, x1, bottom = bbox
    return (x0 - tol) <= cx <= (x1 + tol) and (top - tol) <= cy <= (bottom + tol)


def _extract_page_with_tables(page) -> str:
    """Extract page text and structured tables in reading order without duplicating cell lines.

    Falls back to plain `page.extract_text()` if table detection or filtering fails on a page.
    """
    try:
        found_tables = page.find_tables() or []
        rendered_tables: list[tuple[tuple[float, float, float, float], str]] = []
        for table in found_tables:
            md = format_table_markdown(table.extract() or [])
            if md:
                rendered_tables.append((table.bbox, md))

        if not rendered_tables:
            return page.extract_text() or ""

        rendered_tables.sort(key=lambda item: (item[0][1], item[0][0]))
        table_bboxes = [bbox for bbox, _ in rendered_tables]

        def _outside_all_tables(obj: dict) -> bool:
            x0, x1 = obj.get("x0"), obj.get("x1")
            top, bottom = obj.get("top"), obj.get("bottom")
            if x0 is None or x1 is None or top is None or bottom is None:
                return True
            cx = (x0 + x1) / 2.0
            cy = (top + bottom) / 2.0
            return not any(_point_in_bbox(cx, cy, bbox) for bbox in table_bboxes)

        non_table_page = page.filter(_outside_all_tables)

        def _extract_band(min_y: float | None, max_y: float | None) -> str:
            def _in_band(obj: dict) -> bool:
                top, bottom = obj.get("top"), obj.get("bottom")
                if top is None or bottom is None:
                    return True
                cy = (top + bottom) / 2.0
                if min_y is not None and cy < min_y:
                    return False
                return not (max_y is not None and cy >= max_y)

            return (non_table_page.filter(_in_band).extract_text() or "").strip()

        parts: list[str] = []
        prev_cut: float | None = None
        for bbox, md in rendered_tables:
            band_text = _extract_band(prev_cut, bbox[1])
            if band_text:
                parts.append(band_text)
            parts.append(md)
            prev_cut = bbox[1]

        trailing_text = _extract_band(prev_cut, None)
        if trailing_text:
            parts.append(trailing_text)

        return "\n\n".join(parts)
    except Exception as exc:  # noqa: BLE001 — fallback to plain text on any pdfplumber table error
        logger.warning(
            "Table extraction failed on page %s; falling back to plain text: %s",
            getattr(page, "page_number", "?"),
            exc,
        )
        return page.extract_text() or ""


def extract_pages(pdf_path: Path) -> list[PageText]:
    pages: list[PageText] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = _extract_page_with_tables(page)
            if text.strip():
                pages.append(PageText(source=pdf_path.name, page_number=i, text=text))

    return pages
