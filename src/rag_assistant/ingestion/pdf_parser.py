"""PyMuPDF-based PDF parser with bilingual normalization and an optional OCR hook."""

from __future__ import annotations

import logging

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
_DEFAULT_MAX_PAGES = 200
_DEFAULT_MAX_EXTRACTED_CHARS = 2_000_000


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
                    # Keep sort=False: PyMuPDF's sort=True sorts words left-to-right by X
                    # coordinate, which reverses word order on Arabic (RTL) lines.
                    raw_text = page.get_text("text", sort=False) or ""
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
