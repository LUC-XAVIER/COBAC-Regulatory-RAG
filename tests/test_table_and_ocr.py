import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.chunking import chunk_pages, count_tokens
from app.services.document_service import IngestOutcome, ingest_pdf
from app.services.loader import PageText, extract_pages, format_table_markdown
from app.services.ocr_service import needs_ocr, run_ocr_if_needed
from app.services.storage import LocalStorage


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(page_streams: list[str]) -> bytes:
    """Build a minimal valid PDF 1.4 document with Helvetica text and optional vector lines."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_count = len(page_streams)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(page_count))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode("latin-1"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")

    for i, stream_str in enumerate(page_streams):
        page_obj_num = 4 + 2 * i
        content_obj_num = page_obj_num + 1
        stream_bytes = stream_str.encode("latin-1")
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>"
        ).encode("latin-1")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_obj)

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("latin-1"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def _draw_text(x: float, y: float, text: str, size: int = 11) -> str:
    return f"BT /F1 {size} Tf {x} {y} Td ({_pdf_escape(text)}) Tj ET"


def _draw_table_stream(
    *,
    x0: float,
    y_top: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> str:
    """Emit PDF vector grid lines and cell text so pdfplumber detects a structured table."""
    ops: list[str] = ["0.5 w"]
    total_w = sum(col_widths)
    total_h = row_height * len(rows)
    y_bottom = y_top - total_h

    # Horizontal grid lines
    for r in range(len(rows) + 1):
        y = y_top - r * row_height
        ops.append(f"{x0} {y} m {x0 + total_w} {y} l S")

    # Vertical grid lines
    x = x0
    for w in [0.0, *col_widths]:
        x += w
        ops.append(f"{x} {y_top} m {x} {y_bottom} l S")

    # Cell text
    for r_idx, row in enumerate(rows):
        cell_y = y_top - r_idx * row_height - row_height * 0.65
        cx = x0
        for c_idx, cell in enumerate(row):
            ops.append(_draw_text(cx + 6, cell_y, cell, size=10))
            cx += col_widths[c_idx]

    return "\n".join(ops)


def _make_pdf_with_table(tmp_path: Path, filename: str = "ratios.pdf") -> Path:
    stream = "\n".join(
        [
            _draw_text(50, 740, "Article 4 : Normes prudentielles", size=12),
            _draw_text(50, 715, "Les etablissements assujettis respectent les ratios suivants :", size=10),
            _draw_table_stream(
                x0=50,
                y_top=690,
                col_widths=[180, 140],
                row_height=24,
                rows=[
                    ["Ratio", "Seuil minimum"],
                    ["Solvabilite", "10%"],
                    ["Liquidite", "100%"],
                ],
            ),
            _draw_text(50, 580, "Tout manquement expose l'etablissement a des sanctions.", size=10),
        ]
    )
    pdf_path = tmp_path / filename
    pdf_path.write_bytes(_build_pdf_bytes([stream]))
    return pdf_path


def _make_blank_pdf(tmp_path: Path, filename: str = "scanned.pdf", pages: int = 2) -> Path:
    pdf_path = tmp_path / filename
    pdf_path.write_bytes(_build_pdf_bytes(["" for _ in range(pages)]))
    return pdf_path


def _make_text_pdf(tmp_path: Path, text_lines: list[str], filename: str = "digital.pdf") -> Path:
    ops = [_draw_text(50, 740 - 20 * i, line, size=11) for i, line in enumerate(text_lines)]
    pdf_path = tmp_path / filename
    pdf_path.write_bytes(_build_pdf_bytes(["\n".join(ops)]))
    return pdf_path


class FakeEmbedding:
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(42)
        v = rng.random((len(texts), settings.EMBEDDING_DIM)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------


def test_ocr_config_defaults():
    assert Settings.model_fields["OCR_ENABLED"].default is False
    assert Settings.model_fields["OCR_MIN_CHARS_PER_PAGE"].default == 40
    assert Settings.model_fields["OCR_LANGUAGE"].default == "fra"
    assert Settings.model_fields["OCR_TIMEOUT_SECONDS"].default == 120


def test_ocr_language_validation_rejects_invalid_values():
    base_kwargs = {
        "EMBEDDING_DIM": 384,
        "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
        "NVIDIA_API_KEY": "test-key",
        "NVIDIA_BASE_URL": "https://example.com/v1",
        "NVIDIA_MODEL": "test-model",
        "SECRET_KEY": "a" * 32,
        "AUDIT_HMAC_KEY": "b" * 32,
    }
    assert Settings(**base_kwargs, OCR_LANGUAGE="fra+eng").OCR_LANGUAGE == "fra+eng"
    for bad in ("--malicious", "fra;rm"):
        with pytest.raises(ValidationError):
            Settings(**base_kwargs, OCR_LANGUAGE=bad)


# ---------------------------------------------------------------------------
# Markdown table formatting & PDF table extraction
# ---------------------------------------------------------------------------


def test_format_table_markdown_cleans_cells_and_drops_empty_rows_and_cols():
    raw = [
        ["Ratio\nprudentiel", None, "Seuil | limite"],
        [None, None, None],
        ["Solvabilite", "", "10%"],
        ["Liquidite", "   ", "100%"],
    ]
    md = format_table_markdown(raw)
    assert md == (
        "| Ratio prudentiel | Seuil \\| limite |\n"
        "| --- | --- |\n"
        "| Solvabilite | 10% |\n"
        "| Liquidite | 100% |"
    )


def test_format_table_markdown_ignores_degenerate_single_cell_box():
    assert format_table_markdown([["Titre encadre"]]) == ""
    assert format_table_markdown([]) == ""
    assert format_table_markdown([[None, ""]]) == ""


def test_format_table_markdown_rejects_two_column_prose_layout():
    long_fr = (
        "Les etablissements de microfinance assujettis au present reglement doivent respecter "
        "en permanence les normes prudentielles de solvabilite, de liquidite et de division des risques "
        "fixees par la Commission Bancaire de l'Afrique Centrale."
    )
    long_en = (
        "Microfinance institutions subject to this regulation must continuously comply with "
        "prudential solvency, liquidity, and risk-diversification standards established by the "
        "Central African Banking Commission."
    )
    assert format_table_markdown([[long_fr, long_en], [long_fr, long_en]]) == ""


def test_extract_pages_falls_back_to_plain_text_when_table_detection_raises(tmp_path, caplog):
    pdf_path = _make_text_pdf(
        tmp_path,
        ["Article 1 : Texte lisible malgre une erreur de detection de tableau."],
        "fallback.pdf",
    )

    with (
        patch("pdfplumber.page.Page.find_tables", side_effect=RuntimeError("bad ruling")),
        caplog.at_level("WARNING"),
    ):
        pages = extract_pages(pdf_path)

    assert len(pages) == 1
    assert "Article 1 : Texte lisible" in pages[0].text
    assert any("table extraction failed" in rec.message.lower() for rec in caplog.records)


def test_extract_pages_renders_embedded_table_as_markdown_without_duplication(tmp_path):
    pdf_path = _make_pdf_with_table(tmp_path)
    pages = extract_pages(pdf_path)

    assert len(pages) == 1
    text = pages[0].text

    # Valid Markdown table rows present
    assert "| Ratio | Seuil minimum |" in text
    assert "| --- | --- |" in text
    assert "| Solvabilite | 10% |" in text
    assert "| Liquidite | 100% |" in text

    # Reading order preserved: heading -> intro -> table -> trailing prose
    assert text.index("Article 4 : Normes prudentielles") < text.index("| Ratio | Seuil minimum |")
    assert text.index("| Liquidite | 100% |") < text.index("Tout manquement expose")

    # Non-duplication: table cell text must NOT appear again as raw prose lines
    assert text.count("Solvabilite") == 1
    assert text.count("Liquidite") == 1
    assert text.count("Seuil minimum") == 1


def test_extract_pages_handles_multiple_tables_in_reading_order_without_duplication(tmp_path):
    stream = "\n".join(
        [
            _draw_text(50, 750, "Article 1 : Ratios de solvabilite", size=11),
            _draw_table_stream(
                x0=50,
                y_top=725,
                col_widths=[160, 120],
                row_height=22,
                rows=[
                    ["Indicateur", "Minimum"],
                    ["Fonds propres", "10%"],
                ],
            ),
            _draw_text(50, 640, "Article 2 : Ratios de liquidite", size=11),
            _draw_table_stream(
                x0=50,
                y_top=615,
                col_widths=[160, 120],
                row_height=22,
                rows=[
                    ["Horizon", "Couverture"],
                    ["30 jours", "100%"],
                ],
            ),
            _draw_text(50, 530, "Fin des dispositions.", size=10),
        ]
    )
    pdf_path = tmp_path / "two_tables.pdf"
    pdf_path.write_bytes(_build_pdf_bytes([stream]))

    pages = extract_pages(pdf_path)
    assert len(pages) == 1
    text = pages[0].text

    assert "| Indicateur | Minimum |" in text
    assert "| Fonds propres | 10% |" in text
    assert "| Horizon | Couverture |" in text
    assert "| 30 jours | 100% |" in text

    assert (
        text.index("Article 1 : Ratios de solvabilite")
        < text.index("| Indicateur | Minimum |")
        < text.index("Article 2 : Ratios de liquidite")
        < text.index("| Horizon | Couverture |")
        < text.index("Fin des dispositions.")
    )
    assert text.count("Fonds propres") == 1
    assert text.count("30 jours") == 1


def test_table_chunk_kept_intact_with_preceding_heading(tmp_path):
    pdf_path = _make_pdf_with_table(tmp_path)
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert "Article 4 : Normes prudentielles" in chunk.heading
    assert "| Ratio | Seuil minimum |" in chunk.text
    assert "| --- | --- |" in chunk.text
    assert "| Solvabilite | 10% |" in chunk.text
    assert "| Liquidite | 100% |" in chunk.text


def test_markdown_table_separator_not_stripped_as_repeated_header_across_pages():
    pages = [
        PageText(
            source="multi_tables.pdf",
            page_number=n,
            text=(
                f"Article {n} : Tableau {n}\n"
                "| Categorie | Montant |\n"
                "| --- | --- |\n"
                f"| Categorie {n} | {n * 100} FCFA |"
            ),
        )
        for n in range(1, 6)
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 5
    for chunk in chunks:
        assert "| Categorie | Montant |" in chunk.text
        assert "| --- | --- |" in chunk.text


def test_large_markdown_table_repeats_header_when_split_across_chunks():
    header = "| Poste | Ponderation | Observation |\n| --- | --- | --- |"
    rows = [
        f"| Creance souveraine categorie {i} sur etablissement CEMAC | {i % 100}% | Norme prudentielle {i} |"
        for i in range(40)
    ]
    text = "Article 8 : Ponderation des risques\n" + header + "\n" + "\n".join(rows)
    chunks = chunk_pages([PageText(source="weights.pdf", page_number=1, text=text)], max_tokens=160, overlap_tokens=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert count_tokens(chunk.text) <= 160
        assert "| Poste | Ponderation | Observation |" in chunk.text
        assert "| --- | --- | --- |" in chunk.text


def test_prose_followed_by_large_table_near_token_boundary_has_no_duplicate_or_orphan_headers():
    header = "| Poste | Ponderation |"
    sep = "| --- | --- |"
    table_rows = [f"| Creance categorie {i} CEMAC | {i % 100}% |" for i in range(25)]

    # Test several prose lengths right around the token boundary
    for prose_count in (8, 12, 16, 20):
        prose = "\n".join(
            f"Disposition preliminaire numero {i} applicable aux etablissements."
            for i in range(prose_count)
        )
        text = f"Article 9 : Risques\n{prose}\n{header}\n{sep}\n" + "\n".join(table_rows)
        chunks = chunk_pages(
            [PageText(source="boundary.pdf", page_number=1, text=text)],
            max_tokens=140,
            overlap_tokens=15,
        )
        assert len(chunks) > 2
        for chunk in chunks:
            assert count_tokens(chunk.text) <= 140
            lines = chunk.text.splitlines()
            # Never duplicate header or separator within the same chunk
            assert lines.count(header) <= 1
            assert lines.count(sep) <= 1
            # If a chunk contains a table header or separator, it must also contain at least one data row
            if header in lines or sep in lines:
                assert header in lines and sep in lines
                sep_idx = lines.index(sep)
                assert sep_idx == lines.index(header) + 1
                assert sep_idx + 1 < len(lines)
                assert lines[sep_idx + 1].startswith("| Creance categorie ")


# ---------------------------------------------------------------------------
# OCR fallback service
# ---------------------------------------------------------------------------


def test_needs_ocr_detects_scanned_and_sparse_pdfs(tmp_path):
    scanned = _make_blank_pdf(tmp_path, "blank.pdf", pages=2)
    sparse = _make_text_pdf(tmp_path, ["Page 1"], "sparse.pdf")
    digital = _make_text_pdf(
        tmp_path,
        [
            "Article 1 : Le present reglement fixe les conditions d'exercice de l'activite de microfinance.",
            "Article 2 : Les etablissements doivent maintenir un capital minimum reglementaire.",
        ],
        "digital.pdf",
    )

    assert needs_ocr(scanned, min_chars_per_page=40) is True
    assert needs_ocr(sparse, min_chars_per_page=40) is True
    assert needs_ocr(digital, min_chars_per_page=40) is False


def test_needs_ocr_detects_mixed_digital_and_scanned_pages(tmp_path):
    # Page 1 has > 200 chars so the whole-document average is > 50 chars/page,
    # yet 3 out of 4 pages (75%) are blank scans and still require OCR.
    dense_page = "\n".join(
        _draw_text(50, 740 - 18 * i, f"Article {i} : Disposition reglementaire detaillee de la COBAC.")
        for i in range(6)
    )
    mixed = tmp_path / "mixed_scan.pdf"
    mixed.write_bytes(_build_pdf_bytes([dense_page, "", "", ""]))

    assert needs_ocr(mixed, min_chars_per_page=40) is True


def test_needs_ocr_does_not_trigger_on_short_digital_doc_with_signature_last_page(tmp_path):
    # A 2-page digital regulation whose last page is a short signature block (< 40 chars)
    # is 50% sparse by ratio, but should NOT trigger OCR on a single trailing page.
    dense_page = "\n".join(
        _draw_text(50, 740 - 18 * i, f"Article {i} : Disposition reglementaire detaillee de la COBAC.")
        for i in range(6)
    )
    signature_page = _draw_text(50, 700, "Le President")
    short_doc = tmp_path / "short_digital_with_sig.pdf"
    short_doc.write_bytes(_build_pdf_bytes([dense_page, signature_page]))

    assert needs_ocr(short_doc, min_chars_per_page=40) is False


def test_needs_ocr_samples_tail_pages_to_detect_scanned_annexes(tmp_path):
    # A 26-page document with 20 digital pages followed by 6 blank scanned annexes:
    # head-only sampling (first 20 pages) would miss the annexes, whereas head+tail sampling catches them.
    dense_page = "\n".join(
        _draw_text(50, 740 - 18 * i, f"Article {i} : Disposition reglementaire detaillee de la COBAC.")
        for i in range(4)
    )
    doc_with_annexes = tmp_path / "digital_plus_scanned_annexes.pdf"
    doc_with_annexes.write_bytes(_build_pdf_bytes([dense_page] * 20 + [""] * 6))

    assert needs_ocr(doc_with_annexes, min_chars_per_page=40) is True


def test_run_ocr_if_needed_noop_when_disabled(tmp_path, monkeypatch):
    scanned = _make_blank_pdf(tmp_path)
    monkeypatch.setattr(settings, "OCR_ENABLED", False)

    with patch("app.services.ocr_service.subprocess.run") as mock_run:
        result = run_ocr_if_needed(scanned)

    assert result == scanned
    mock_run.assert_not_called()


def test_run_ocr_if_needed_skips_digital_pdf_when_enabled(tmp_path, monkeypatch):
    digital = _make_text_pdf(
        tmp_path,
        ["Article 1 : Texte reglementaire complet et parfaitement lisible sur cette page de reglement COBAC."],
    )
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    with patch("app.services.ocr_service.subprocess.run") as mock_run:
        result = run_ocr_if_needed(digital)

    assert result == digital
    mock_run.assert_not_called()


def test_run_ocr_if_needed_warns_and_falls_back_when_binary_missing(tmp_path, monkeypatch, caplog):
    scanned = _make_blank_pdf(tmp_path)
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    with (
        patch("app.services.ocr_service.shutil.which", return_value=None),
        caplog.at_level("WARNING"),
    ):
        result = run_ocr_if_needed(scanned)

    assert result == scanned
    assert any("ocrmypdf" in rec.message.lower() for rec in caplog.records)


def test_run_ocr_if_needed_runs_ocrmypdf_and_preserves_filename(tmp_path, monkeypatch):
    scanned = _make_blank_pdf(tmp_path, "reglement_scan.pdf")
    readable = _make_text_pdf(
        tmp_path,
        ["Article 1 : Texte extrait par OCR pour les etablissements de microfinance."],
        "ocr_source.pdf",
    )
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    def fake_subprocess_run(cmd, **kwargs):
        assert kwargs.get("shell", False) is False
        assert "--skip-text" in cmd
        lang_idx = cmd.index("--language")
        assert cmd[lang_idx + 1] == settings.OCR_LANGUAGE
        assert "--" in cmd
        out_path = Path(cmd[-1])
        out_path.write_bytes(readable.read_bytes())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        patch("app.services.ocr_service.shutil.which", return_value="/usr/bin/ocrmypdf"),
        patch("app.services.ocr_service.subprocess.run", side_effect=fake_subprocess_run) as mock_run,
    ):
        result = run_ocr_if_needed(scanned)

    mock_run.assert_called_once()
    assert result != scanned
    assert result.exists()
    assert result.name == "reglement_scan.pdf"


def test_run_ocr_if_needed_falls_back_gracefully_on_subprocess_error(tmp_path, monkeypatch, caplog):
    scanned = _make_blank_pdf(tmp_path)
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    with (
        patch("app.services.ocr_service.shutil.which", return_value="/usr/bin/ocrmypdf"),
        patch(
            "app.services.ocr_service.subprocess.run",
            return_value=SimpleNamespace(returncode=1, stdout="", stderr="ocr failed"),
        ),
        caplog.at_level("WARNING"),
    ):
        result = run_ocr_if_needed(scanned)

    assert result == scanned
    assert any("ocr" in rec.message.lower() for rec in caplog.records)


def test_run_ocr_if_needed_cleans_up_partial_file_on_timeout(tmp_path, monkeypatch, caplog):
    scanned = _make_blank_pdf(tmp_path, "timeout_scan.pdf")
    out_dir = tmp_path / "ocr_out"
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    def fake_timeout(cmd, **kwargs):
        assert kwargs.get("encoding") == "utf-8"
        Path(cmd[-1]).write_bytes(b"partial")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    with (
        patch("app.services.ocr_service.shutil.which", return_value="/usr/bin/ocrmypdf"),
        patch("app.services.ocr_service.subprocess.run", side_effect=fake_timeout),
        caplog.at_level("WARNING"),
    ):
        result = run_ocr_if_needed(scanned, output_dir=out_dir)

    assert result == scanned
    assert not (out_dir / "timeout_scan.pdf").exists()
    assert any("ocr" in rec.message.lower() for rec in caplog.records)


# ---------------------------------------------------------------------------
# End-to-end ingest_pdf OCR integration
# ---------------------------------------------------------------------------


def test_ingest_scanned_pdf_fails_with_clear_reason_when_ocr_disabled(tmp_path, db_session, monkeypatch):
    scanned = _make_blank_pdf(tmp_path, "scan_no_text.pdf")
    storage = LocalStorage(tmp_path / "storage")
    monkeypatch.setattr(settings, "OCR_ENABLED", False)

    result = ingest_pdf(db_session, storage, FakeEmbedding(), "scan_no_text.pdf", scanned.read_bytes())

    assert result.outcome == IngestOutcome.FAILED
    assert result.reason == "no extractable text (scanned PDF?)"


def test_ingest_scanned_pdf_succeeds_when_ocr_enabled(tmp_path, db_session, monkeypatch):
    scanned = _make_blank_pdf(tmp_path, "scan_ok.pdf")
    ocr_produced = _make_text_pdf(
        tmp_path,
        [
            "Article 1 : Objet",
            "Le present reglement fixe les regles prudentielles des etablissements de credit.",
        ],
        "ocr_result.pdf",
    )
    storage = LocalStorage(tmp_path / "storage")
    monkeypatch.setattr(settings, "OCR_ENABLED", True)

    def fake_subprocess_run(cmd, **kwargs):
        out_path = Path(cmd[-1])
        out_path.write_bytes(ocr_produced.read_bytes())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        patch("app.services.ocr_service.shutil.which", return_value="/usr/bin/ocrmypdf"),
        patch("app.services.ocr_service.subprocess.run", side_effect=fake_subprocess_run),
    ):
        result = ingest_pdf(db_session, storage, FakeEmbedding(), "scan_ok.pdf", scanned.read_bytes())

    assert result.outcome == IngestOutcome.INGESTED
    assert result.chunks >= 1
