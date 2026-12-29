"""PyMuPDF-based PDF parser with bilingual normalization and an optional OCR hook."""

from __future__ import annotations

import logging
import unicodedata
from typing import Any

import pymupdf

from rag_assistant.ingestion.base import BaseOCRAdapter, DocumentParseError
from rag_assistant.ingestion.normalizer import (
    detect_language,
    normalize_display_text,
    normalize_search_text,
    unmapped_glyph_stats,
)
from rag_assistant.schemas.documents import LanguageCode, PageContent, ParsedDocument

logger = logging.getLogger(__name__)

_PDF_MAGIC_HEADER = b"%PDF-"
_PDF_HEADER_SCAN_BYTES = 1024
_MIN_UNMAPPED_GLYPHS_FOR_WARNING = 3
_BROKEN_ENCODING_RATIO_THRESHOLD = 0.20
_DEFAULT_MAX_PAGES = 1000
_DEFAULT_MAX_EXTRACTED_CHARS = 5_000_000

_ARABIC_BASE_LETTERS: frozenset[str] = frozenset(
    {chr(cp) for cp in range(0x0621, 0x064B)}
    | {"\u0671", "\u067e", "\u0686", "\u0698", "\u06a9", "\u06af", "\u06cc"}
)
_DIGIT_CHARS: frozenset[str] = frozenset("0123456789٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")
_NUMERIC_SEPARATORS: frozenset[str] = frozenset(".,/")
_LATIN_LETTERS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ZERO_WIDTH_EPS = 0.05
_LIGATURE_EDGE_TOL = 0.5
_RTL_SPACE_GAP_RATIO = 0.12
_LTR_SPACE_GAP_RATIO = 0.18
_MIN_SPACE_GAP_PT = 1.0

_GlyphItem = tuple[str, tuple[float, float, float, float], float]


def _is_combining_or_format(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) in ("Mn", "Me", "Cf")


def _extract_line_from_rawdict(line: dict[str, Any]) -> str:
    """Reconstruct a single PDF line from `rawdict` glyph geometry with RTL/LTR fidelity.

    Handles common Arabic publishing PDF quirks (such as InDesign/Linotype books) without
    altering standard English, bilingual, or `/ActualText` PDFs:
    1. Reconstructs missing inter-word spaces encoded solely via horizontal coordinate jumps.
    2. Reverses visual-order multi-letter Arabic ligatures where `ToUnicode` emits zero-width
       Arabic base letter(s) sharing the right edge of the immediately following Arabic letter.
    3. Reorders digit (and embedded Latin) runs stored right-to-left on RTL lines back into
       left-to-right reading order based on glyph `x0` coordinates.
    """
    items: list[_GlyphItem] = []
    for span in line.get("spans", []):
        size = float(span.get("size", 12.0) or 12.0)
        for ch_info in span.get("chars", []):
            ch = ch_info.get("c", "")
            if not ch:
                continue
            raw_bbox = ch_info.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bbox = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            items.append((ch, bbox, size))

    if not items:
        return ""

    # Lines emitted via /ActualText or single-origin dummy glyphs share one x0 coordinate;
    # return stream order directly without geometric interference.
    distinct_x0 = {
        round(bbox[0], 2)
        for ch, bbox, _ in items
        if not ch.isspace() and (bbox[2] - bbox[0]) > _ZERO_WIDTH_EPS
    }
    if len(distinct_x0) <= 1:
        return "".join(ch for ch, _, _ in items)

    # Determine dominant horizontal flow direction along the line.
    rtl_steps = 0
    ltr_steps = 0
    last_x0: float | None = None
    for ch, bbox, _ in items:
        if ch.isspace() or (bbox[2] - bbox[0]) <= _ZERO_WIDTH_EPS:
            continue
        if last_x0 is not None:
            if bbox[0] < last_x0 - 0.1:
                rtl_steps += 1
            elif bbox[0] > last_x0 + 0.1:
                ltr_steps += 1
        last_x0 = bbox[0]

    is_rtl = rtl_steps > ltr_steps and rtl_steps >= 2

    if is_rtl:
        items = _fix_rtl_visual_ligatures(items)
        items = _fix_rtl_reversed_ltr_runs(items)

    return _emit_line_with_geometric_spaces(items, is_rtl=is_rtl)


def _fix_rtl_visual_ligatures(items: list[_GlyphItem]) -> list[_GlyphItem]:
    """Reverse visual-order multi-letter Arabic ligatures identified by zero-width prefix glyphs."""
    fixed: list[_GlyphItem] = []
    i = 0
    n = len(items)

    while i < n:
        ch, bbox, size = items[i]
        if ch in _ARABIC_BASE_LETTERS and (bbox[2] - bbox[0]) <= _ZERO_WIDTH_EPS:
            j = i + 1
            while (
                j < n
                and items[j][0] in _ARABIC_BASE_LETTERS
                and (items[j][1][2] - items[j][1][0]) <= _ZERO_WIDTH_EPS
                and abs(items[j][1][0] - bbox[0]) <= _LIGATURE_EDGE_TOL
            ):
                j += 1
            if (
                j < n
                and items[j][0] in _ARABIC_BASE_LETTERS
                and (items[j][1][2] - items[j][1][0]) > _ZERO_WIDTH_EPS
                and abs(items[j][1][2] - bbox[0]) <= _LIGATURE_EDGE_TOL
            ):
                group = items[i : j + 1]
                anchor_bbox = group[-1][1]
                anchor_size = group[-1][2]
                reversed_chars = [item[0] for item in reversed(group)]
                for idx, rch in enumerate(reversed_chars):
                    if idx == len(reversed_chars) - 1:
                        fixed.append((rch, anchor_bbox, anchor_size))
                    else:
                        zero_bbox = (
                            anchor_bbox[2],
                            anchor_bbox[1],
                            anchor_bbox[2],
                            anchor_bbox[3],
                        )
                        fixed.append((rch, zero_bbox, anchor_size))
                i = j + 1
                continue

        fixed.append((ch, bbox, size))
        i += 1

    return fixed


def _scan_digit_run_end(items: list[_GlyphItem], start: int) -> int:
    """Return exclusive end index of a contiguous digit run (including internal `.`/`,`/`/`)."""
    n = len(items)
    j = start + 1
    while j < n:
        ch_j = items[j][0]
        if ch_j in _DIGIT_CHARS or (
            ch_j in _NUMERIC_SEPARATORS and j + 1 < n and items[j + 1][0] in _DIGIT_CHARS
        ):
            j += 1
        else:
            break
    return j


def _fix_rtl_reversed_ltr_runs(items: list[_GlyphItem]) -> list[_GlyphItem]:
    """Reorder digit and ASCII Latin runs that were emitted right-to-left on an RTL line."""
    reordered: list[_GlyphItem] = []
    i = 0
    n = len(items)

    while i < n:
        ch = items[i][0]
        if ch in _DIGIT_CHARS:
            j = _scan_digit_run_end(items, i)
            run = items[i:j]
            if len(run) >= 2 and run[0][1][0] > run[-1][1][0] + 0.1:
                run = list(reversed(run))
            reordered.extend(run)
            i = j
            continue

        if ch in _LATIN_LETTERS:
            j = i + 1
            while j < n and items[j][0] in _LATIN_LETTERS:
                j += 1
            run = items[i:j]
            if len(run) >= 2 and run[0][1][0] > run[-1][1][0] + 0.1:
                run = list(reversed(run))
            reordered.extend(run)
            i = j
            continue

        reordered.append(items[i])
        i += 1

    return reordered


def _emit_line_with_geometric_spaces(items: list[_GlyphItem], *, is_rtl: bool) -> str:
    """Emit line characters while inserting spaces across inter-word horizontal gaps."""
    out: list[str] = []
    prev_left: float | None = None
    prev_right: float | None = None
    prev_size = 12.0
    prev_was_space = True

    i = 0
    n = len(items)
    while i < n:
        ch, bbox, size = items[i]
        if ch.isspace():
            if not prev_was_space:
                out.append(" ")
                prev_was_space = True
            prev_left = None
            prev_right = None
            i += 1
            continue

        # Treat embedded LTR runs (digits / Latin words) on RTL lines as a single bbox unit
        # so internal left-to-right character steps never trigger false inter-character spaces.
        if is_rtl and (ch in _DIGIT_CHARS or ch in _LATIN_LETTERS):
            if ch in _DIGIT_CHARS:
                j = _scan_digit_run_end(items, i)
            else:
                j = i + 1
                while j < n and items[j][0] in _LATIN_LETTERS:
                    j += 1
            run = items[i:j]
            run_x0 = min(r[1][0] for r in run)
            run_x1 = max(r[1][2] for r in run)
            if not prev_was_space and prev_left is not None:
                gap = prev_left - run_x1
                if gap >= max(_MIN_SPACE_GAP_PT, _RTL_SPACE_GAP_RATIO * min(prev_size, size)):
                    out.append(" ")
            out.append("".join(r[0] for r in run))
            prev_left = run_x0
            prev_right = run_x1
            prev_size = size
            prev_was_space = False
            i = j
            continue

        width = bbox[2] - bbox[0]
        if width <= _ZERO_WIDTH_EPS or _is_combining_or_format(ch):
            out.append(ch)
            i += 1
            continue

        if not prev_was_space and prev_left is not None and prev_right is not None:
            ref_size = min(prev_size, size)
            if is_rtl:
                gap = prev_left - bbox[2]
                threshold = max(_MIN_SPACE_GAP_PT, _RTL_SPACE_GAP_RATIO * ref_size)
            else:
                gap = bbox[0] - prev_right
                threshold = max(_MIN_SPACE_GAP_PT, _LTR_SPACE_GAP_RATIO * ref_size)
            if gap >= threshold:
                out.append(" ")

        out.append(ch)
        prev_left = bbox[0]
        prev_right = bbox[2]
        prev_size = size
        prev_was_space = False
        i += 1

    return "".join(out)


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract page text using `rawdict` glyph geometry (preserving RTL logical order)."""
    plain_text = str(page.get_text("text", sort=False) or "")
    raw = page.get_text("rawdict", sort=False)
    if not isinstance(raw, dict):
        return plain_text

    lines_out: list[str] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text = _extract_line_from_rawdict(line).strip()
            if line_text:
                lines_out.append(line_text)

    geo_text = "\n".join(lines_out)
    # Guard against MuPDF rawdict truncating text on null/unmapped /ActualText spans.
    if len(plain_text.strip()) > 0 and len(geo_text) < len(plain_text.strip()) * 0.5:
        return plain_text
    return geo_text


class PyMuPDFParser:
    """Extract page-by-page text from digital PDFs using PyMuPDF.

    If a page yields fewer characters than `min_chars_per_page`, the parser
    either delegates that page to an optional `BaseOCRAdapter` or flags it in
    `low_text_pages` and `warnings` so users know it may be a scanned image.
    Enforces `max_pages` and `max_extracted_chars` bounds to defend against
    page-count and decompression-bomb PDFs.
    """

    def __init__(
        self,
        min_chars_per_page: int = 20,
        ocr_adapter: BaseOCRAdapter | None = None,
        ocr_dpi: int = 200,
        max_pages: int = _DEFAULT_MAX_PAGES,
        max_extracted_chars: int = _DEFAULT_MAX_EXTRACTED_CHARS,
    ) -> None:
        if max_pages < 1:
            raise ValueError("max_pages must be positive.")
        if max_extracted_chars < 1:
            raise ValueError("max_extracted_chars must be positive.")
        self.min_chars_per_page = min_chars_per_page
        self.ocr_adapter = ocr_adapter
        self.ocr_dpi = ocr_dpi
        self.max_pages = max_pages
        self.max_extracted_chars = max_extracted_chars

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Parse raw PDF bytes into a `ParsedDocument` with page-level metadata."""
        if not file_bytes or not file_bytes[:_PDF_HEADER_SCAN_BYTES].lstrip().startswith(
            _PDF_MAGIC_HEADER
        ):
            raise DocumentParseError(
                f"File '{filename}' is not a valid PDF (missing %PDF- header)."
            )

        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise DocumentParseError(
                        f"PDF '{filename}' is password-protected and cannot be indexed."
                    )
                if doc.page_count > self.max_pages:
                    raise DocumentParseError(
                        f"PDF '{filename}' exceeds the maximum allowed page count "
                        f"of {self.max_pages} pages."
                    )

                pages: list[PageContent] = []
                low_text_pages: list[int] = []
                broken_encoding_pages: list[int] = []
                detected_languages: set[LanguageCode] = set()
                total_extracted_chars = 0

                for page_idx, page in enumerate(doc.pages(), start=1):
                    # Extract via rawdict glyph geometry with sort=False to preserve Arabic RTL
                    # logical order and reconstruct missing inter-word spaces / visual ligatures.
                    raw_text = _extract_page_text(page)
                    total_extracted_chars += len(raw_text)
                    if total_extracted_chars > self.max_extracted_chars:
                        raise DocumentParseError(
                            f"PDF '{filename}' exceeds the maximum extracted text limit "
                            f"of {self.max_extracted_chars} characters."
                        )
                    unmapped_count, unmapped_ratio = unmapped_glyph_stats(raw_text)
                    has_broken_encoding = (
                        unmapped_count >= _MIN_UNMAPPED_GLYPHS_FOR_WARNING
                        and unmapped_ratio >= _BROKEN_ENCODING_RATIO_THRESHOLD
                    )
                    display_text = normalize_display_text(raw_text)
                    used_ocr = False

                    needs_ocr = len(display_text) < self.min_chars_per_page or has_broken_encoding
                    if needs_ocr and self.ocr_adapter is not None:
                        logger.info(
                            "Page %d of '%s' needs OCR (chars=%d, min=%d, unmapped_glyphs=%d); "
                            "invoking OCR adapter.",
                            page_idx,
                            filename,
                            len(display_text),
                            self.min_chars_per_page,
                            unmapped_count,
                        )
                        pixmap = page.get_pixmap(dpi=self.ocr_dpi)
                        ocr_text = self.ocr_adapter.extract_text_from_page_image(
                            pixmap.tobytes("png"),
                            page_number=page_idx,
                        )
                        if ocr_text and ocr_text.strip():
                            raw_text = ocr_text
                            display_text = normalize_display_text(ocr_text)
                            used_ocr = True
                            has_broken_encoding = False

                    is_low_text = len(display_text) < self.min_chars_per_page
                    if is_low_text:
                        low_text_pages.append(page_idx)
                    if has_broken_encoding:
                        broken_encoding_pages.append(page_idx)

                    search_text = normalize_search_text(display_text)
                    language = detect_language(display_text)
                    if language != "unknown":
                        detected_languages.add(language)

                    pages.append(
                        PageContent(
                            page_number=page_idx,
                            raw_text=raw_text,
                            display_text=display_text,
                            search_text=search_text,
                            language=language,
                            char_count=len(display_text),
                            used_ocr=used_ocr,
                            is_low_text=is_low_text,
                        )
                    )

                warnings: list[str] = []
                if low_text_pages:
                    pages_str = ", ".join(str(p) for p in low_text_pages)
                    warnings.append(
                        f"Pages [{pages_str}] contain little or no selectable text and may be "
                        "scanned images. Configure an OCR adapter to extract scanned pages."
                    )
                if broken_encoding_pages:
                    pages_str = ", ".join(str(p) for p in broken_encoding_pages)
                    warnings.append(
                        f"Pages [{pages_str}] contain unmapped or corrupted font glyphs "
                        "(likely a broken or missing ToUnicode font map). Configure an OCR "
                        "adapter to recover text from these pages."
                    )

                ordered_languages: list[LanguageCode] = (
                    sorted(detected_languages) if detected_languages else ["unknown"]
                )

                return ParsedDocument(
                    filename=filename,
                    page_count=len(pages),
                    pages=pages,
                    low_text_pages=low_text_pages,
                    languages=ordered_languages,
                    warnings=warnings,
                )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(f"Failed to open PDF '{filename}': {exc}") from exc
