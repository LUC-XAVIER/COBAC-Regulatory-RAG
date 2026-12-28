import logging
import shutil
import subprocess
from pathlib import Path

import pdfplumber

from app.core.config import settings

logger = logging.getLogger("uvicorn.error")


def needs_ocr(
    pdf_path: Path,
    min_chars_per_page: int | None = None,
    *,
    sparse_page_ratio: float = 0.25,
    max_sample_pages: int = 20,
) -> bool:
    """Return True when at least `sparse_page_ratio` of sampled pages fall below text threshold.

    Uses per-page sparsity (rather than a whole-document average) so mixed digital+scanned
    PDFs still trigger OCR (`ocrmypdf --skip-text` leaves digital pages untouched), and caps
    inspection to the first `max_sample_pages` pages to avoid full-PDF double extraction.
    """
    threshold = settings.OCR_MIN_CHARS_PER_PAGE if min_chars_per_page is None else min_chars_per_page
    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            return False
        sample = pdf.pages[:max_sample_pages]
        sparse_pages = sum(1 for page in sample if len((page.extract_text() or "").strip()) < threshold)
    return (sparse_pages / len(sample)) >= sparse_page_ratio


def run_ocr_if_needed(pdf_path: Path, output_dir: Path | None = None) -> Path:
    """Run optional OCRmyPDF fallback on scanned/sparse PDFs when OCR_ENABLED is True.

    Returns the path to the OCR-processed PDF (preserving the original filename so
    citation sources stay unchanged), or the original `pdf_path` if OCR is disabled,
    unnecessary, unavailable, or fails.
    """
    if not settings.OCR_ENABLED:
        return pdf_path

    if not needs_ocr(pdf_path):
        return pdf_path

    ocrmypdf_bin = shutil.which("ocrmypdf")
    if ocrmypdf_bin is None:
        logger.warning(
            "OCR_ENABLED is True and %s has sparse/no text, but 'ocrmypdf' is not installed on PATH; skipping OCR.",
            pdf_path.name,
        )
        return pdf_path

    target_dir = output_dir if output_dir is not None else (pdf_path.parent / "ocr")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / pdf_path.name

    cmd = [
        ocrmypdf_bin,
        "--skip-text",
        "--language",
        settings.OCR_LANGUAGE,
        "--",
        str(pdf_path),
        str(out_path),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=settings.OCR_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        out_path.unlink(missing_ok=True)
        logger.warning("OCR fallback failed for %s: %s", pdf_path.name, exc)
        return pdf_path

    if result.returncode != 0 or not out_path.exists():
        out_path.unlink(missing_ok=True)
        stderr_snippet = (result.stderr or "").strip()[:300]
        logger.warning(
            "OCR fallback returned exit code %s for %s: %s",
            result.returncode,
            pdf_path.name,
            stderr_snippet,
        )
        return pdf_path

    logger.info("OCR fallback succeeded for %s", pdf_path.name)
    return out_path
