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
_TERMINAL_SENTENCE_PUNCT: frozenset[str] = frozenset(".؟!")
_NON_TERMINAL_BLOCK_END_PUNCT: frozenset[str] = frozenset(".؟!:")

_GlyphItem = tuple[str, tuple[float, float, float, float], float]
_ExtractedLine = tuple[str, tuple[float, float, float, float], bool, bool]


def _is_combining_or_format(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) in ("Mn", "Me", "Cf")


def _is_arabic_letter(ch: str) -> bool:
    """Return True for Arabic base letters and Arabic Presentation Form glyphs."""
    if not ch:
        return False
    if ch in _ARABIC_BASE_LETTERS:
        return True
    cp = ord(ch)
    return 0x066E <= cp <= 0x06D3 or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFC


def _extract_line_from_rawdict(line: dict[str, Any]) -> str:
    """Reconstruct a single PDF line from `rawdict` glyph geometry with RTL/LTR fidelity."""
    text, _, _ = _extract_line_with_meta(line)
    return text


def _extract_line_with_meta(line: dict[str, Any]) -> tuple[str, bool, bool]:
    """Reconstruct a single PDF line and return `(text, is_rtl, runs_reordered)`.

    Handles common Arabic publishing PDF quirks (InDesign/Linotype books and ReportLab /
    python-bidi visual-order PDFs) without altering standard English, bilingual, or
    `/ActualText` PDFs:
    1. Reconstructs missing inter-word spaces encoded solely via horizontal coordinate jumps.
    2. Reverses visual-order multi-letter Arabic ligatures where `ToUnicode` emits zero-width
       Arabic base letter(s) sharing the right edge of the immediately following Arabic letter.
    3. Reorders visual-LTR directional runs on RTL lines back into right-to-left reading order
       using glyph `x` coordinates (no-op when runs are already in RTL order).
    4. Reorders digit (and embedded Latin) runs stored right-to-left on RTL lines back into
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
        return "", False, False

    # Lines emitted via /ActualText or single-origin dummy glyphs share one x0 coordinate;
    # return stream order directly without geometric interference.
    distinct_x0 = {
        round(bbox[0], 2)
        for ch, bbox, _ in items
        if not ch.isspace() and (bbox[2] - bbox[0]) > _ZERO_WIDTH_EPS
    }
    if len(distinct_x0) <= 1:
        return "".join(ch for ch, _, _ in items), False, False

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
    runs_reordered = False

    if is_rtl:
        items = _fix_rtl_visual_ligatures(items)
        items, runs_reordered = _reorder_rtl_visual_runs(items)
        items = _fix_rtl_reversed_ltr_runs(items)

    return _emit_line_with_geometric_spaces(items, is_rtl=is_rtl), is_rtl, runs_reordered


def _glyph_run_kind(ch: str) -> str:
    if ch in _DIGIT_CHARS or ch in _LATIN_LETTERS:
        return "ltr"
    if _is_arabic_letter(ch) or _is_combining_or_format(ch):
        return "rtl"
    if ch.isspace():
        return "space"
    return "punct"


def _reorder_rtl_visual_runs(items: list[_GlyphItem]) -> tuple[list[_GlyphItem], bool]:
    """Reorder RTL line segments emitted in visual left-to-right order back to right-to-left.

    Some PDF generators (e.g., ReportLab with `python-bidi`) emit each Arabic run right-to-left
    internally while emitting runs across the line from left to right (`[left_run, 25, right_run]`).
    Splitting on script-class boundaries and rightward x jumps and sorting runs by descending `x1`
    restores logical reading order while acting as a no-op on already-logical RTL lines.
    """
    if len(items) < 2:
        return items, False

    runs: list[list[_GlyphItem]] = []
    cur: list[_GlyphItem] = []
    cur_kind: str | None = None
    last_x0: float | None = None

    for idx, item in enumerate(items):
        ch, bbox, _ = item
        kind = _glyph_run_kind(ch)
        width = bbox[2] - bbox[0]

        # Keep internal numeric separators (.,/) attached to an active LTR digit run.
        if (
            kind == "punct"
            and ch in _NUMERIC_SEPARATORS
            and cur_kind == "ltr"
            and idx + 1 < len(items)
            and items[idx + 1][0] in _DIGIT_CHARS
        ):
            kind = "ltr"

        if not cur:
            cur = [item]
            cur_kind = None if kind == "space" else kind
            if width > _ZERO_WIDTH_EPS and kind != "space":
                last_x0 = bbox[0]
            continue

        start_new = False
        if kind != "space":
            if cur_kind is not None and kind != cur_kind:
                # Keep punctuation attached to an active RTL run when it continues leftward
                # (normal RTL trailing punctuation); split on LTR transitions or rightward jumps.
                if (
                    cur_kind == "rtl"
                    and kind == "punct"
                    and last_x0 is not None
                    and bbox[0] <= last_x0 + 1.0
                ):
                    kind = "rtl"
                else:
                    start_new = True
            elif (
                cur_kind == "rtl"
                and width > _ZERO_WIDTH_EPS
                and last_x0 is not None
                and bbox[0] > last_x0 + 1.0
            ):
                # Inside a contiguous RTL run, x0 moves leftward; a rightward jump starts a new run.
                start_new = True

        if start_new:
            runs.append(cur)
            cur = [item]
            cur_kind = None if kind == "space" else kind
            last_x0 = bbox[0] if (width > _ZERO_WIDTH_EPS and kind != "space") else None
        else:
            cur.append(item)
            if kind != "space":
                if cur_kind is None:
                    cur_kind = kind
                if width > _ZERO_WIDTH_EPS:
                    last_x0 = bbox[0]

    if cur:
        runs.append(cur)

    if len(runs) < 2:
        return items, False

    def _run_right_x(run: list[_GlyphItem]) -> float:
        xs = [g[1][2] for g in run if not g[0].isspace() and (g[1][2] - g[1][0]) > _ZERO_WIDTH_EPS]
        if xs:
            return max(xs)
        return max(g[1][2] for g in run)

    run_xs = [_run_right_x(r) for r in runs]
    asc_steps = sum(1 for a, b in zip(run_xs, run_xs[1:], strict=False) if b > a + 1.0)
    desc_steps = sum(1 for a, b in zip(run_xs, run_xs[1:], strict=False) if b < a - 1.0)
    if asc_steps <= desc_steps:
        return items, False

    ordered_runs = sorted(runs, key=_run_right_x, reverse=True)
    flattened: list[_GlyphItem] = []
    for r in ordered_runs:
        flattened.extend(r)
    return flattened, True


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
            if not prev_was_space:
                prev_char = out[-1][-1] if out and out[-1] else ""
                needs_script_space = _is_arabic_letter(prev_char)
                if prev_left is not None:
                    gap = prev_left - run_x1
                    if needs_script_space or gap >= max(
                        _MIN_SPACE_GAP_PT, _RTL_SPACE_GAP_RATIO * min(prev_size, size)
                    ):
                        out.append(" ")
                elif needs_script_space:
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
            prev_char = out[-1][-1] if out and out[-1] else ""
            if is_rtl:
                gap = prev_left - bbox[2]
                threshold = max(_MIN_SPACE_GAP_PT, _RTL_SPACE_GAP_RATIO * ref_size)
                if gap >= threshold or (_is_arabic_letter(ch) and prev_char in _DIGIT_CHARS):
                    out.append(" ")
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


def _maybe_fix_inverted_rtl_paragraphs(records: list[_ExtractedLine]) -> list[str]:
    """Repair bottom-to-top inverted multi-line RTL paragraphs produced by visual-order PDFs.

    Only activates on RTL-dominant pages where visual-LTR run reordering occurred (a reliable
    fingerprint of visual-order PDF builders such as ReportLab + `python-bidi`). Within each
    contiguous uniform-spacing RTL paragraph group, reverses line order only when the top line
    ends with terminal punctuation (`.`/`؟`/`!`) while the shorter bottom line has none.
    """
    if len(records) < 2:
        return [r[0] for r in records]

    rtl_count = sum(1 for _, _, is_rtl, _ in records if is_rtl)
    any_reordered = any(reordered for _, _, _, reordered in records)
    if not any_reordered or rtl_count < 2 or rtl_count < len(records) / 2:
        return [r[0] for r in records]

    # Estimate normal intra-paragraph vertical line spacing from positive line-to-line steps.
    positive_dys = [
        records[i + 1][1][1] - records[i][1][1]
        for i in range(len(records) - 1)
        if 4.0 <= (records[i + 1][1][1] - records[i][1][1]) <= 40.0
    ]
    if not positive_dys:
        return [r[0] for r in records]
    sorted_dys = sorted(positive_dys)
    median_dy = sorted_dys[len(sorted_dys) // 2]
    para_break_dy = median_dy * 1.12

    # Group contiguous RTL lines separated by normal intra-paragraph vertical spacing.
    groups: list[list[_ExtractedLine]] = []
    cur_group: list[_ExtractedLine] = []
    for rec in records:
        if not cur_group:
            cur_group = [rec]
            continue
        prev = cur_group[-1]
        dy = rec[1][1] - prev[1][1]
        same_para = prev[2] and rec[2] and (0.0 <= dy <= para_break_dy)
        if same_para:
            cur_group.append(rec)
        else:
            groups.append(cur_group)
            cur_group = [rec]
    if cur_group:
        groups.append(cur_group)

    out_lines: list[str] = []
    for grp in groups:
        if len(grp) >= 2:
            top_text = grp[0][0].rstrip()
            bot_text = grp[-1][0].rstrip()
            top_width = grp[0][1][2] - grp[0][1][0]
            bot_width = grp[-1][1][2] - grp[-1][1][0]
            is_inverted_para = (
                bool(top_text)
                and bool(bot_text)
                and top_text[-1] in _TERMINAL_SENTENCE_PUNCT
                and bot_text[-1] not in _NON_TERMINAL_BLOCK_END_PUNCT
                and bot_width < top_width * 0.92
            )
            if is_inverted_para:
                grp = list(reversed(grp))
        out_lines.extend(rec[0] for rec in grp)
    return out_lines


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract page text using `rawdict` glyph geometry (preserving RTL logical order)."""
    plain_text = str(page.get_text("text", sort=False) or "")
    raw = page.get_text("rawdict", sort=False)
    if not isinstance(raw, dict):
        return plain_text

    records: list[_ExtractedLine] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text, is_rtl, reordered = _extract_line_with_meta(line)
            cleaned_line = line_text.strip()
            if cleaned_line:
                lb = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                bbox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
                records.append((cleaned_line, bbox, is_rtl, reordered))

    lines_out = _maybe_fix_inverted_rtl_paragraphs(records)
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
