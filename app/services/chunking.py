import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from transformers import AutoTokenizer

from app.core.config import settings
from app.services.loader import PageText

PREAMBLE_HEADING = "Préambule et textes visés"
SIGNATURE_HEADING = "Signature et adoption"
E5_HARD_TOKEN_LIMIT = 512
MIN_TOKEN_LIMIT = 32
MAX_HEADING_CHARS = 120

# A real article heading: "Article 7", "Article 7 :", "Article 7 -", "Article 7 (nouveau)",
# "Art. 7.", "ARTICLE PREMIER", "ARTICLE 1ER", "Article Ier", "Article unique", "Article 7 bis -".
# The number must be followed by end-of-line or punctuation so in-text references such as
# "Article 12 du présent règlement" or "Article 12, alinéa 2" are NOT treated as headings.
ARTICLE_LABEL_RE = re.compile(
    r"^(?:Article|ARTICLE|Art\.)\s+"
    r"(?:1er|1ER|Ier|IER|premier|Premier|PREMIER|unique|Unique|UNIQUE|\d+|[IVXLC]+)"
    r"(?:\s*(?:bis|ter|quater))?"
)
ARTICLE_RE = re.compile(
    r"^(?:Article|ARTICLE|Art\.)\s+"
    r"(?:1er|1ER|Ier|IER|premier|Premier|PREMIER|unique|Unique|UNIQUE|\d+|[IVXLC]+)"
    r"(?:\s*(?:bis|ter|quater))?"
    r"\s*(?:$|[:.\-–—(])"
)

# Structural hierarchy headings in French COBAC/CEMAC/BEAC texts (ordered by nesting level).
HIERARCHY_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (
        1,
        re.compile(
            r"^(?:TITRE|Titre)\s+"
            r"(?:\d+|premier|Premier|PREMIER|1er|1ER|Ier|IER|unique|Unique|UNIQUE|[IVXLC]+)"
            r"\s*(?:$|[:.\-–—])"
        ),
    ),
    (
        2,
        re.compile(
            r"^(?:CHAPITRE|Chapitre)\s+"
            r"(?:\d+|premier|Premier|PREMIER|1er|1ER|Ier|IER|unique|Unique|UNIQUE|[IVXLC]+)"
            r"\s*(?:$|[:.\-–—])"
        ),
    ),
    (
        3,
        re.compile(
            r"^(?:SECTION|Section)\s+"
            r"(?:\d+|première|Première|PREMIERE|PREMIÈRE|1ère|1ere|1ÈRE|1ERE|Ière|IÈRE|IERE|"
            r"unique|Unique|UNIQUE|[IVXLC]+)"
            r"\s*(?:$|[:.\-–—])"
        ),
    ),
    (
        4,
        re.compile(
            r"^(?:SOUS-SECTION|Sous-section|Sous-Section)\s+"
            r"(?:\d+|première|Première|PREMIERE|PREMIÈRE|1ère|1ere|1ÈRE|1ERE|Ière|IÈRE|IERE|"
            r"unique|Unique|UNIQUE|[IVXLC]+)"
            r"\s*(?:$|[:.\-–—])"
        ),
    ),
)

# Standalone hierarchy heading without inline subtitle (e.g. "TITRE II" followed by "SANCTIONS" on next line).
STANDALONE_HIERARCHY_RE = re.compile(
    r"^(?:TITRE|Titre|CHAPITRE|Chapitre|SECTION|Section|SOUS-SECTION|Sous-section|Sous-Section)\s+"
    r"(?:\d+|premier|Premier|PREMIER|première|Première|PREMIERE|PREMIÈRE|"
    r"1er|1ER|1ère|1ere|1ÈRE|1ERE|Ier|IER|Ière|IÈRE|IERE|"
    r"unique|Unique|UNIQUE|[IVXLC]+)\s*$"
)

# Top-level Roman numeral sections used in non-article circulars/decisions (e.g. "I. Objet").
# Explicitly bounded to I..XX so legal abbreviations like "L. 511-1" or "C. civ." do not match.
ROMAN_SECTION_RE = re.compile(
    r"^(?:XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\s*[.\-–—:]\s+\S+"
)

# Annex headings that may follow a closing signature block.
ANNEXE_RE = re.compile(
    r"^(?:ANNEXE|Annexe)(?:\s+(?:\d+|[IVXLC]+|unique|Unique|UNIQUE))?\s*(?:$|[:.\-–—])"
)

# Closing signature/adoption markers at the end of a regulatory text.
SIGNATURE_RE = re.compile(
    r"^(?:Fait\s+à\s+\S|Adopté\s+à\s+\S|"
    r"Ainsi\s+(?:délibéré|décidé|fait)(?:\s+et\s+(?:fait|délibéré|décidé|adopté))?|"
    r"Pour\s+la\s+Commission\s+Bancaire|"
    r"Pour\s+le\s+Conseil(?:\s+des\s+Ministres)?\s*(?:$|,)|(?:Ont\s+signé|Signé)\s*(?:$|:))",
    re.IGNORECASE,
)

# Preferred sub-item split boundaries inside long articles (e.g. "1.", "2)", "1°", "a)", "- ").
SUBITEM_RE = re.compile(
    r"^(?:\d+\s*[.)°]\s+|[a-zA-Z]\s*[.)]\s+|[ivxlcdm]+\s*[.)]\s+|[-•–—]\s+)"
)

PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:/|sur)\s*\d+)?$", re.IGNORECASE)

PAGE_IN_LINE_RE = re.compile(
    r"\b(?:page|p\.)\s*\d+(?:\s*(?:/|sur|of)\s*\d+)?|\b\d+\s*(?:/|sur)\s*\d+\b",
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+")

TABLE_SEPARATOR_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")


def _is_table_line(text: str) -> bool:
    return text.startswith("|") and text.endswith("|") and text.count("|") >= 2


def _is_table_separator(text: str) -> bool:
    return bool(TABLE_SEPARATOR_RE.match(text))


@lru_cache(maxsize=1)
def _get_tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL, local_files_only=True)


def count_tokens(text: str) -> int:
    """Count exact E5 tokens for a passage chunk including the 'passage: ' prefix and special tokens."""
    tokenizer = _get_tokenizer()
    encoded = tokenizer(
        f"passage: {text}",
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    return len(encoded["input_ids"])


def _count_raw_tokens(text: str) -> int:
    """Count raw E5 tokens without 'passage: ' prefix or special tokens (used for overlap sizing)."""
    tokenizer = _get_tokenizer()
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )
    return len(encoded["input_ids"])


@dataclass
class Chunk:
    text: str
    source: str
    page: int                    # first page of the chunk
    page_end: int | None = None  # last page, when the chunk spans several pages
    heading: str = ""            # e.g. "TITRE I : ... > Article 7 : Capital minimum"
    doc_title: str = ""

    @property
    def page_label(self) -> str:
        if self.page_end and self.page_end != self.page:
            return f"{self.page}-{self.page_end}"
        return str(self.page)


def _title_from_source(source: str) -> str:
    return Path(source).stem.replace("_", " ")


class Line(NamedTuple):
    text: str
    page: int
    source: str


class _Unit(NamedTuple):
    heading: str       # full heading stored on Chunk.heading (including hierarchy breadcrumb)
    unit_label: str    # local unit heading (e.g. "Article 7 : Capital"), empty for headingless units
    breadcrumb: str    # parent hierarchy path (e.g. "TITRE I : ... > CHAPITRE 1 : ...")
    lines: list[Line]


def _hierarchy_level(text: str) -> int | None:
    for level, pattern in HIERARCHY_PATTERNS:
        if pattern.match(text):
            return level
    return None


def _is_structural_line(text: str) -> bool:
    return bool(
        ARTICLE_RE.match(text)
        or _hierarchy_level(text) is not None
        or ANNEXE_RE.match(text)
    )


def chunk_pages(
    pages: list[PageText],
    *,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    """Chunk extracted PDF pages into semantically coherent, E5-token-bounded chunks.

    - Preserves TITRE / CHAPITRE / SECTION / SOUS-SECTION hierarchy context.
    - Keeps each Article together (even across pages), splitting long articles at
      numbered sub-item boundaries while staying strictly under 512 E5 tokens.
    - Supports non-article circulars/decisions via hierarchy and Roman-numeral headings.
    - Isolates closing signature blocks from the final article.
    """
    raw_limit = max_tokens if max_tokens is not None else settings.MAX_TOKENS
    if raw_limit < MIN_TOKEN_LIMIT:
        raise ValueError(f"max_tokens must be at least {MIN_TOKEN_LIMIT}")
    token_limit = min(raw_limit, E5_HARD_TOKEN_LIMIT - 1)

    raw_overlap = overlap_tokens if overlap_tokens is not None else settings.OVERLAP_TOKENS
    overlap = min(max(0, raw_overlap), token_limit - 1)

    chunks: list[Chunk] = []
    for unit in _split_into_units(_clean_lines(pages)):
        chunks.extend(_pack(unit, max_tokens=token_limit, overlap_tokens=overlap))
    return chunks


def _clean_lines(pages: list[PageText]) -> list[Line]:
    """Flatten all pages into lines, dropping page numbers and repeated headers/footers."""
    per_page = [[line.strip() for line in p.text.splitlines() if line.strip()] for p in pages]

    # A short line that appears on many pages is a running header or footer.
    counts: dict[str, int] = {}
    for lines in per_page:
        for norm in {
            _normalize(line)
            for line in lines
            if not _is_structural_line(line) and not _is_table_line(line)
        }:
            counts[norm] = counts.get(norm, 0) + 1
    threshold = max(3, int(0.4 * len(pages)))
    repeated = {n for n, c in counts.items() if c >= threshold}

    out: list[Line] = []
    for page, lines in zip(pages, per_page):
        for line in lines:
            if PAGE_NUMBER_RE.match(line):
                continue
            if (
                not _is_structural_line(line)
                and not _is_table_line(line)
                and len(line) < 100
                and _normalize(line) in repeated
            ):
                continue
            out.append(Line(line, page.page_number, page.source))
    return out


def _normalize(line: str) -> str:
    return PAGE_IN_LINE_RE.sub("#", line.lower())


def _format_breadcrumb(hierarchy: dict[int, str], *, max_level: int | None = None) -> str:
    parts = [
        hierarchy[lvl]
        for lvl in sorted(hierarchy)
        if max_level is None or lvl < max_level
    ]
    return " > ".join(parts)


def _has_later_body_heading(lines: list[Line], start_idx: int, *, has_articles: bool) -> bool:
    """Return True if another article/section/hierarchy heading appears before any Annexe or EOF."""
    for line in lines[start_idx:]:
        text = line.text
        if ANNEXE_RE.match(text):
            return False
        if ARTICLE_RE.match(text) or _hierarchy_level(text) is not None:
            return True
        if not has_articles and ROMAN_SECTION_RE.match(text):
            return True
    return False


def _extract_unit_label(text: str, *, is_article: bool = False) -> str:
    """Return a concise unit label for Chunk.heading and continuation headers.

    Short headings (<= MAX_HEADING_CHARS) are kept verbatim; inline-prose articles
    exceeding the cap fall back to their canonical article label (e.g. 'Article 1er').
    """
    if len(text) <= MAX_HEADING_CHARS:
        return text
    if is_article:
        m = ARTICLE_LABEL_RE.match(text)
        if m:
            return m.group(0).strip()
    clipped = text[:MAX_HEADING_CHARS].rsplit(" ", 1)[0].rstrip(" :-–—;,.")
    return f"{clipped}…" if clipped else text[:MAX_HEADING_CHARS]


def _split_into_units(lines: list[Line]) -> list[_Unit]:
    """Group lines into logical units (articles, hierarchy/Roman sections, annexes, signature)."""
    if not lines:
        return []

    has_articles = any(ARTICLE_RE.match(line.text) for line in lines)
    units: list[_Unit] = []
    hierarchy: dict[int, str] = {}

    unit_label = ""
    unit_breadcrumb = ""
    current: list[Line] = []
    in_signature = False

    def flush() -> None:
        nonlocal current
        if not current:
            return
        if unit_breadcrumb and unit_label:
            full_heading = f"{unit_breadcrumb} > {unit_label}"
        else:
            full_heading = unit_label or unit_breadcrumb
        units.append(_Unit(full_heading, unit_label, unit_breadcrumb, current))
        current = []

    i = 0
    while i < len(lines):
        line = lines[i]
        text = line.text

        # Annexes always start a fresh unit even after a closing signature block.
        if ANNEXE_RE.match(text):
            flush()
            in_signature = False
            hierarchy.clear()
            unit_label = text
            unit_breadcrumb = ""
            current = [line]
            i += 1
            continue

        # Isolate closing signature blocks only when no structural body headings follow before Annexe/EOF.
        if (
            not in_signature
            and SIGNATURE_RE.match(text)
            and (units or current)
            and not _has_later_body_heading(lines, i + 1, has_articles=has_articles)
        ):
            flush()
            in_signature = True
            unit_label = SIGNATURE_HEADING
            unit_breadcrumb = ""
            current = [line]
            i += 1
            continue

        if in_signature:
            current.append(line)
            i += 1
            continue

        h_level = _hierarchy_level(text)
        if h_level is not None:
            heading_text = text
            # Absorb a short non-structural subtitle on the immediately following line
            # (e.g. "TITRE II\nSANCTIONS" -> "TITRE II : SANCTIONS").
            if STANDALONE_HIERARCHY_RE.match(text) and i + 1 < len(lines):
                nxt = lines[i + 1].text
                if (
                    len(nxt) <= 100
                    and not _is_structural_line(nxt)
                    and not SIGNATURE_RE.match(nxt)
                    and not SUBITEM_RE.match(nxt)
                    and (has_articles or not ROMAN_SECTION_RE.match(nxt))
                ):
                    heading_text = f"{text} : {nxt}"
                    i += 1

            hierarchy[h_level] = heading_text
            for deeper in [k for k in hierarchy if k > h_level]:
                del hierarchy[deeper]

            if has_articles:
                # Flush previous unit and reset active unit context so any introductory lines
                # before the next Article inherit the new hierarchy rather than the prior article.
                flush()
                unit_label = ""
                unit_breadcrumb = _format_breadcrumb(hierarchy)
                i += 1
                continue

            # Non-article document (circular/decision): hierarchy lines define units.
            flush()
            unit_breadcrumb = _format_breadcrumb(hierarchy, max_level=h_level)
            unit_label = _extract_unit_label(heading_text)
            current = [Line(heading_text, line.page, line.source)]
            i += 1
            continue

        if has_articles and ARTICLE_RE.match(text):
            flush()
            unit_breadcrumb = _format_breadcrumb(hierarchy)
            unit_label = _extract_unit_label(text, is_article=True)
            current = [line]
            i += 1
            continue

        if not has_articles and ROMAN_SECTION_RE.match(text):
            flush()
            unit_breadcrumb = _format_breadcrumb(hierarchy)
            unit_label = _extract_unit_label(text)
            current = [line]
            i += 1
            continue

        current.append(line)
        i += 1

    flush()

    if len(units) > 1 and units[0].heading == "":
        first = units[0]
        units[0] = _Unit(PREAMBLE_HEADING, PREAMBLE_HEADING, "", first.lines)

    return units


def _truncate_to_token_budget(text: str, budget: int) -> str:
    """Truncate text cleanly to at most `budget` raw E5 tokens."""
    if budget <= 0:
        return ""
    if _count_raw_tokens(text) <= budget:
        return text
    tokenizer = _get_tokenizer()
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=budget, verbose=False)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def _header_prefix(unit: _Unit, *, continued: bool, max_tokens: int) -> str:
    """Build optional hierarchy breadcrumb and '(suite)' header, preserving '[...]' and '(suite)'."""
    has_breadcrumb = bool(unit.breadcrumb)
    has_suite = bool(continued and unit.unit_label)
    if not has_breadcrumb and not has_suite:
        return ""

    header_budget = max(8, int(max_tokens * 0.35))
    parts: list[str] = []

    if has_breadcrumb and has_suite:
        suite_suffix = " (suite)"
        suite_suffix_toks = _count_raw_tokens(suite_suffix)
        label_budget = max(4, min(header_budget // 2, _count_raw_tokens(unit.unit_label) + suite_suffix_toks))
        breadcrumb_budget = max(4, header_budget - label_budget - 2)  # reserve tokens for '[' and ']'
        bc = _truncate_to_token_budget(unit.breadcrumb, breadcrumb_budget)
        if bc:
            parts.append(f"[{bc}]")
        lbl = _truncate_to_token_budget(unit.unit_label, max(2, label_budget - suite_suffix_toks))
        if lbl:
            parts.append(f"{lbl}{suite_suffix}")
    elif has_breadcrumb:
        bc = _truncate_to_token_budget(unit.breadcrumb, max(2, header_budget - 2))
        if bc:
            parts.append(f"[{bc}]")
    else:
        suite_suffix = " (suite)"
        suite_suffix_toks = _count_raw_tokens(suite_suffix)
        lbl = _truncate_to_token_budget(unit.unit_label, max(2, header_budget - suite_suffix_toks))
        if lbl:
            parts.append(f"{lbl}{suite_suffix}")

    return "\n".join(parts)


def _render_chunk_text(unit: _Unit, lines: list[Line], *, continued: bool, max_tokens: int) -> str:
    body = "\n".join(line.text for line in lines)
    header = _header_prefix(unit, continued=continued, max_tokens=max_tokens)
    return f"{header}\n{body}" if header else body


def _slice_oversized_word(word: str, line: Line, unit: _Unit, max_tokens: int) -> list[Line]:
    """Hard-split a single whitespace-free token that exceeds `max_tokens`."""
    tokenizer = _get_tokenizer()
    header = _header_prefix(unit, continued=True, max_tokens=max_tokens)
    overhead = count_tokens(f"{header}\n" if header else "")
    body_budget = max(1, max_tokens - overhead)

    def piece_fits(piece: str) -> bool:
        return (
            count_tokens(
                _render_chunk_text(unit, [Line(piece, line.page, line.source)], continued=True, max_tokens=max_tokens)
            )
            <= max_tokens
        )

    ids = tokenizer(word, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    out: list[Line] = []
    start = 0
    while start < len(ids):
        end = min(len(ids), start + body_budget)
        piece = tokenizer.decode(ids[start:end], skip_special_tokens=True).strip()
        # SentencePiece decode->re-encode can add 1-2 boundary tokens; shrink until it strictly fits.
        while end > start + 1 and piece and not piece_fits(piece):
            end -= 1
            piece = tokenizer.decode(ids[start:end], skip_special_tokens=True).strip()
        if piece:
            out.append(Line(piece, line.page, line.source))
        start = end
    return out or [Line(word[:max_tokens], line.page, line.source)]


def _split_oversized_line(line: Line, unit: _Unit, max_tokens: int) -> list[Line]:
    """Break a single line that exceeds max_tokens into sentence-, word-, or token-bounded lines."""
    if count_tokens(_render_chunk_text(unit, [line], continued=True, max_tokens=max_tokens)) <= max_tokens:
        return [line]

    segments = SENTENCE_SPLIT_RE.split(line.text)
    out: list[Line] = []
    buf = ""

    def fits(text: str) -> bool:
        return count_tokens(
            _render_chunk_text(unit, [Line(text, line.page, line.source)], continued=True, max_tokens=max_tokens)
        ) <= max_tokens

    def flush_buf() -> None:
        nonlocal buf
        if buf:
            out.append(Line(buf, line.page, line.source))
            buf = ""

    for seg in segments:
        candidate = f"{buf} {seg}".strip() if buf else seg
        if fits(candidate):
            buf = candidate
            continue

        flush_buf()
        if fits(seg):
            buf = seg
            continue

        # Fallback: split an individual giant sentence by words, then by tokens if a single word overflows.
        words = seg.split()
        word_buf = ""
        for word in words:
            w_cand = f"{word_buf} {word}".strip() if word_buf else word
            if fits(w_cand):
                word_buf = w_cand
            else:
                if word_buf:
                    out.append(Line(word_buf, line.page, line.source))
                    word_buf = ""
                if fits(word):
                    word_buf = word
                else:
                    out.extend(_slice_oversized_word(word, line, unit, max_tokens))
        if word_buf:
            out.append(Line(word_buf, line.page, line.source))

    flush_buf()
    return out or [line]


def _find_subitem_split_index(
    unit: _Unit,
    current: list[Line],
    *,
    continued: bool,
    max_tokens: int,
) -> int | None:
    """Return the latest numbered sub-item index in `current` that leaves a substantial prefix."""
    start_idx = (
        2
        if (
            not continued
            and unit.unit_label
            and len(current) > 1
            and current[0].text.startswith(unit.unit_label)
        )
        else 1
    )
    min_prefix_tokens = int(max_tokens * 0.35)

    for idx in range(len(current) - 1, start_idx - 1, -1):
        if SUBITEM_RE.match(current[idx].text):
            prefix_tokens = count_tokens(
                _render_chunk_text(unit, current[:idx], continued=continued, max_tokens=max_tokens)
            )
            if prefix_tokens >= min_prefix_tokens:
                return idx
    return None


def _pack(unit: _Unit, *, max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    """Pack one logical unit into chunks strictly bounded by `max_tokens` E5 tokens."""
    expanded: list[Line] = []
    for line in unit.lines:
        expanded.extend(_split_oversized_line(line, unit, max_tokens))

    chunks: list[Chunk] = []
    current: list[Line] = []
    continued = False
    active_table_header: list[Line] = []
    table_body_start_idx: int = -1

    def flush(batch: list[Line]) -> None:
        text = _render_chunk_text(unit, batch, continued=continued, max_tokens=max_tokens)
        chunks.append(
            Chunk(
                text=text,
                source=batch[0].source,
                page=batch[0].page,
                page_end=batch[-1].page,
                heading=unit.heading,
                doc_title=_title_from_source(batch[0].source),
            )
        )

    def fits(batch: list[Line], *, is_continued: bool) -> bool:
        return count_tokens(_render_chunk_text(unit, batch, continued=is_continued, max_tokens=max_tokens)) <= max_tokens

    def _is_only_unit_heading(batch: list[Line]) -> bool:
        return (
            not continued
            and bool(unit.unit_label)
            and len(batch) == 1
            and batch[0].text.startswith(unit.unit_label)
        )

    for idx, line in enumerate(expanded):
        # Detect start of a Markdown table block (header row + separator row)
        if (
            _is_table_line(line.text)
            and idx + 1 < len(expanded)
            and _is_table_separator(expanded[idx + 1].text)
        ):
            active_table_header = [line, expanded[idx + 1]]
            table_body_start_idx = idx + 2
            # Collect the full table block to check if pre-flushing prose keeps the table intact
            # or avoids splitting off an orphaned header/separator with zero data rows.
            end_idx = idx + 2
            while end_idx < len(expanded) and _is_table_line(expanded[end_idx].text):
                end_idx += 1
            table_block = expanded[idx:end_idx]
            min_table_prefix = expanded[idx : min(end_idx, idx + 3)]
            if (
                current
                and not _is_only_unit_heading(current)
                and not _is_table_line(current[-1].text)
                and (
                    (
                        not fits(current + table_block, is_continued=continued)
                        and fits(table_block, is_continued=True)
                    )
                    or not fits(current + min_table_prefix, is_continued=continued)
                )
            ):
                flush(current)
                continued = True
                current = []
        elif not _is_table_line(line.text):
            # Note: an oversized single table row split by _split_oversized_line will also
            # lose leading/trailing '|' and reset active_table_header for subsequent rows.
            active_table_header = []
            table_body_start_idx = -1

        if current and not fits(current + [line], is_continued=continued):
            # Inside a Markdown table body: repeat table header + separator on continuation chunks.
            if active_table_header and _is_table_line(line.text) and idx >= table_body_start_idx:
                flush(current)
                continued = True
                if fits(active_table_header + [line], is_continued=True):
                    current = list(active_table_header)
                else:
                    current = []
            # If the incoming line itself begins a numbered sub-item, flush current intact
            # and start cleanly at the new sub-item without overlap.
            elif SUBITEM_RE.match(line.text):
                flush(current)
                continued = True
                current = []
            else:
                split_idx = _find_subitem_split_index(
                    unit, current, continued=continued, max_tokens=max_tokens
                )
                if split_idx is not None:
                    flush(current[:split_idx])
                    continued = True
                    tail = current[split_idx:]
                    # Re-pack carried tail safely if '(suite)' header pushed it over max_tokens.
                    current = []
                    for tail_line in tail:
                        if current and not fits(current + [tail_line], is_continued=True):
                            flush(current)
                            current = _overlap_tail(current, overlap_tokens)
                            while current and not fits(current + [tail_line], is_continued=True):
                                current = current[1:]
                        current.append(tail_line)
                    if current and not fits(current + [line], is_continued=True):
                        flush(current)
                        current = _overlap_tail(current, overlap_tokens)
                else:
                    flush(current)
                    continued = True
                    current = _overlap_tail(current, overlap_tokens)

            # Trim overlap if overlap + new line would still exceed max_tokens.
            while current and not fits(current + [line], is_continued=continued):
                current = current[1:]

        current.append(line)

    if current:
        flush(current)
    return chunks


def _overlap_tail(lines: list[Line], overlap_tokens: int) -> list[Line]:
    if overlap_tokens <= 0 or len(lines) <= 1:
        return []
    tail: list[Line] = []
    for line in reversed(lines[1:]):  # never carry over the whole chunk
        if _is_table_line(line.text):
            break
        candidate = [line] + tail
        if _count_raw_tokens("\n".join(item.text for item in candidate)) > overlap_tokens:
            break
        tail = candidate
    return tail
