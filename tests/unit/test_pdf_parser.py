"""Unit tests for PyMuPDFParser, including bilingual extraction and OCR hook."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from rag_assistant.ingestion.base import DocumentParseError
from rag_assistant.ingestion.normalizer import normalize_display_text
from rag_assistant.ingestion.pdf_parser import (
    PyMuPDFParser,
    _extract_line_from_rawdict,
    _maybe_fix_inverted_rtl_paragraphs,
)


class FakeOCRAdapter:
    """Deterministic OCR test double used to verify the parser's OCR extension hook."""

    def __init__(self, text_by_page: dict[int, str]) -> None:
        self.text_by_page = text_by_page
        self.called_pages: list[int] = []

    def extract_text_from_page_image(self, image_bytes: bytes, page_number: int) -> str:
        assert image_bytes.startswith(b"\x89PNG")
        self.called_pages.append(page_number)
        return self.text_by_page.get(page_number, "")


def test_parser_extracts_bilingual_multi_page_pdf(
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Parser should extract English and Arabic pages with accurate page numbers and languages."""
    pdf_bytes = pdf_factory(
        [
            "Enterprise Security Policy: All employees must enable multi-factor authentication.",
            "سياسة العمل عن بعد: يسمح للموظفين بالعمل عن بعد يومين في الأسبوع بموافقة المدير.",
        ]
    )
    parser = PyMuPDFParser(min_chars_per_page=20)
    parsed = parser.parse(pdf_bytes, filename="bilingual_handbook.pdf")

    assert parsed.filename == "bilingual_handbook.pdf"
    assert parsed.page_count == 2
    assert parsed.low_text_pages == []
    assert parsed.warnings == []
    assert set(parsed.languages) == {"ar", "en"}

    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].language == "en"
    assert "multi-factor authentication" in parsed.pages[0].display_text

    assert parsed.pages[1].page_number == 2
    assert parsed.pages[1].language == "ar"
    assert "سياسة العمل عن بعد" in parsed.pages[1].display_text
    assert "الأسبوع" in parsed.pages[1].display_text


def test_parser_flags_low_text_pages_without_ocr(
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Blank or scanned pages without an OCR adapter should be reported in warnings."""
    pdf_bytes = pdf_factory(
        [
            "Page one has plenty of selectable English text for normal indexing.",
            "",
        ]
    )
    parser = PyMuPDFParser(min_chars_per_page=20)
    parsed = parser.parse(pdf_bytes, filename="partial_scan.pdf")

    assert parsed.page_count == 2
    assert parsed.low_text_pages == [2]
    assert parsed.pages[1].is_low_text is True
    assert parsed.pages[1].used_ocr is False
    assert len(parsed.warnings) == 1
    assert "2" in parsed.warnings[0]


def test_parser_invokes_ocr_hook_on_low_text_pages(
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """When an OCR adapter is configured, low-text pages should delegate to it."""
    pdf_bytes = pdf_factory(
        [
            "Digital page with selectable text that does not need OCR.",
            "",
        ]
    )
    fake_ocr = FakeOCRAdapter(
        {2: "Recovered OCR text from scanned page two for enterprise policy compliance."}
    )
    parser = PyMuPDFParser(min_chars_per_page=20, ocr_adapter=fake_ocr)
    parsed = parser.parse(pdf_bytes, filename="scanned_page.pdf")

    assert fake_ocr.called_pages == [2]
    assert parsed.low_text_pages == []
    assert parsed.warnings == []
    assert parsed.pages[1].used_ocr is True
    assert parsed.pages[1].is_low_text is False
    assert "Recovered OCR text" in parsed.pages[1].display_text


def test_parser_rejects_non_pdf_bytes() -> None:
    """Invalid or non-PDF payloads should raise DocumentParseError cleanly."""
    parser = PyMuPDFParser()

    with pytest.raises(DocumentParseError, match="not a valid PDF"):
        parser.parse(b"Hello, this is plain text, not a PDF.", filename="fake.pdf")

    with pytest.raises(DocumentParseError, match="not a valid PDF"):
        parser.parse(b"", filename="empty.pdf")


def test_parser_detects_broken_tounicode_glyphs_and_supports_ocr_recovery(
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Pages with high U+FFFD/PUA ratios must warn without OCR and invoke OCR when configured."""
    garbled_page = ("\ufffd" * 15) + ("\ue010" * 15) + " valid policy fragment"
    pdf_bytes = pdf_factory(
        [
            "Normal English policy page with clean embedded font text.",
            garbled_page,
        ]
    )

    parser_no_ocr = PyMuPDFParser(min_chars_per_page=10)
    parsed = parser_no_ocr.parse(pdf_bytes, filename="broken_cmap.pdf")

    assert any("ToUnicode" in w and "2" in w for w in parsed.warnings)
    assert "\ufffd" not in parsed.pages[1].display_text
    assert "\ue010" not in parsed.pages[1].display_text

    fake_ocr = FakeOCRAdapter(
        {2: "المادة ١٥: نص مسترجع عبر OCR من صفحة ذات خط غير قابل للاستخراج."}
    )
    parser_with_ocr = PyMuPDFParser(min_chars_per_page=10, ocr_adapter=fake_ocr)
    recovered = parser_with_ocr.parse(pdf_bytes, filename="broken_cmap.pdf")

    assert fake_ocr.called_pages == [2]
    assert recovered.pages[1].used_ocr is True
    assert recovered.warnings == []
    assert "المادة ١٥" in recovered.pages[1].display_text


def test_parser_extracts_eval_arabic_corpus_without_split_shadda_words() -> None:
    """Real embedded-font Arabic corpus PDF must not split shadda words after NFKC."""
    corpus_pdf = Path(__file__).resolve().parents[2] / "eval" / "corpus" / "hr_remote_work_ar.pdf"
    parsed = PyMuPDFParser().parse(corpus_pdf.read_bytes(), filename=corpus_pdf.name)

    assert "المَادَّةُ" in parsed.pages[0].display_text
    assert "المادة 15" in parsed.pages[0].search_text
    assert "الماد ة" not in parsed.pages[0].search_text
    assert "السَّنَوِيَّةُ" in parsed.pages[1].display_text
    assert "السنوية" in parsed.pages[1].search_text


def test_parser_rejects_excessive_page_count_and_extracted_text_bombs(
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Parser must enforce max_pages and max_extracted_chars to prevent PDF DoS."""
    many_pages_pdf = pdf_factory(["Page 1 text", "Page 2 text", "Page 3 text"])
    with pytest.raises(DocumentParseError, match="maximum allowed page count"):
        PyMuPDFParser(max_pages=2).parse(many_pages_pdf, filename="many_pages.pdf")

    large_text_pdf = pdf_factory(["A" * 500, "B" * 500])
    with pytest.raises(DocumentParseError, match="maximum extracted text limit"):
        PyMuPDFParser(max_extracted_chars=600).parse(large_text_pdf, filename="bomb.pdf")


def test_rawdict_reconstructs_glued_rtl_words_ligatures_and_reversed_digits() -> None:
    """Synthetic Hindawi/Linotype rawdict line must recover spaces, ligatures, and digits."""
    # Simulates an RTL line with:
    # - visual-order 2-letter ligature ('ر' w=0 + 'ي' w>0 -> 'ير') in "فيرنون" and "شهير"
    # - missing space glyphs encoded only via +3.6 pt horizontal jumps
    # - reversed Arabic-Indic year digits ('٨','٢','٩','١' decreasing x0 -> '١٩٢٨')
    line = {
        "spans": [
            {
                "size": 13.0,
                "chars": [
                    # "فيرنون" with visual-order ('ر', w=0) + ('ي', w>0)
                    {"c": "ﻓ", "bbox": (390.9, 100.0, 395.7, 113.0)},
                    {"c": "ر", "bbox": (390.9, 100.0, 390.9, 113.0)},
                    {"c": "ي", "bbox": (383.6, 100.0, 390.9, 113.0)},
                    {"c": "ﻧ", "bbox": (380.2, 100.0, 384.3, 113.0)},
                    {"c": "ﻮ", "bbox": (375.1, 100.0, 380.2, 113.0)},
                    {"c": "ن", "bbox": (368.7, 100.0, 375.4, 113.0)},
                    # +3.6 pt jump (no space glyph) -> "لودر"
                    {"c": "ﻟ", "bbox": (361.6, 100.0, 365.1, 113.0)},
                    {"c": "ﻮ", "bbox": (356.5, 100.0, 361.6, 113.0)},
                    {"c": "د", "bbox": (352.5, 100.0, 357.4, 113.0)},
                    {"c": "ر", "bbox": (347.1, 100.0, 352.5, 113.0)},
                    # +3.7 pt jump (no space glyph) -> "شهير" with visual-order ('ر','ي')
                    {"c": "ﺷ", "bbox": (335.1, 100.0, 343.4, 113.0)},
                    {"c": "ﻬ", "bbox": (329.9, 100.0, 335.1, 113.0)},
                    {"c": "ر", "bbox": (329.9, 100.0, 329.9, 113.0)},
                    {"c": "ي", "bbox": (322.6, 100.0, 329.9, 113.0)},
                    # +3.6 pt jump -> reversed Arabic-Indic year "٨٢٩١" -> "١٩٢٨"
                    {"c": "٨", "bbox": (312.8, 100.0, 319.0, 113.0)},
                    {"c": "٢", "bbox": (306.6, 100.0, 312.8, 113.0)},
                    {"c": "٩", "bbox": (300.4, 100.0, 306.6, 113.0)},
                    {"c": "١", "bbox": (294.2, 100.0, 300.4, 113.0)},
                ],
            }
        ]
    }

    extracted = normalize_display_text(_extract_line_from_rawdict(line))
    assert extracted == "فيرنون لودر شهير ١٩٢٨"


def test_rawdict_preserves_ltr_english_and_already_ordered_rtl_digits() -> None:
    """LTR English lines and RTL lines with already-LTR digits must not be corrupted."""
    ltr_line = {
        "spans": [
            {
                "size": 12.0,
                "chars": [
                    {"c": "A", "bbox": (50.0, 100.0, 58.0, 112.0)},
                    {"c": "r", "bbox": (58.0, 100.0, 62.0, 112.0)},
                    {"c": "t", "bbox": (62.0, 100.0, 66.0, 112.0)},
                    # +3.5 pt jump (missing space) -> "15"
                    {"c": "1", "bbox": (69.5, 100.0, 75.5, 112.0)},
                    {"c": "5", "bbox": (75.5, 100.0, 81.5, 112.0)},
                ],
            }
        ]
    }
    assert _extract_line_from_rawdict(ltr_line) == "Art 15"

    rtl_ltr_digits = {
        "spans": [
            {
                "size": 12.0,
                "chars": [
                    {"c": "ا", "bbox": (300.0, 100.0, 303.0, 112.0)},
                    {"c": "ل", "bbox": (296.0, 100.0, 300.0, 112.0)},
                    {"c": "م", "bbox": (290.0, 100.0, 296.0, 112.0)},
                    {"c": "ا", "bbox": (287.0, 100.0, 290.0, 112.0)},
                    {"c": "د", "bbox": (282.0, 100.0, 287.0, 112.0)},
                    {"c": "ة", "bbox": (277.0, 100.0, 282.0, 112.0)},
                    {"c": " ", "bbox": (274.0, 100.0, 277.0, 112.0)},
                    # Already left-to-right x0: '١' (262) before '٥' (268)
                    {"c": "١", "bbox": (262.0, 100.0, 268.0, 112.0)},
                    {"c": "٥", "bbox": (268.0, 100.0, 274.0, 112.0)},
                ],
            }
        ]
    }
    assert _extract_line_from_rawdict(rtl_ltr_digits) == "المادة ١٥"


def test_rawdict_reorders_visual_ltr_rtl_runs_with_presentation_forms_and_digits() -> None:
    """Visual-LTR RTL runs (e.g. ReportLab/python-bidi) reorder right-to-left cleanly."""
    # Emits: [left run ' يوما' (x=210..240), '28' (x=240..256), right run 'الحد' (x=256..290)]
    # using Arabic Presentation Form glyphs.
    line = {
        "spans": [
            {
                "size": 12.0,
                "chars": [
                    # Leftmost run: "يوما" flowing RTL within itself (x=236 -> 212)
                    {"c": "ﻳ", "bbox": (232.0, 100.0, 238.0, 112.0)},
                    {"c": "ﻮ", "bbox": (226.0, 100.0, 232.0, 112.0)},
                    {"c": "ﻣ", "bbox": (220.0, 100.0, 226.0, 112.0)},
                    {"c": "ﺎ", "bbox": (214.0, 100.0, 220.0, 112.0)},
                    # Middle digit run "28" (x=242..256)
                    {"c": "2", "bbox": (242.0, 100.0, 249.0, 112.0)},
                    {"c": "8", "bbox": (249.0, 100.0, 256.0, 112.0)},
                    # Rightmost run: "الحد" flowing RTL within itself (x=284 -> 260)
                    {"c": "ﺍ", "bbox": (280.0, 100.0, 286.0, 112.0)},
                    {"c": "ﻟ", "bbox": (274.0, 100.0, 280.0, 112.0)},
                    {"c": "ﺤ", "bbox": (268.0, 100.0, 274.0, 112.0)},
                    {"c": "ﺪ", "bbox": (262.0, 100.0, 268.0, 112.0)},
                ],
            }
        ]
    }
    extracted = normalize_display_text(_extract_line_from_rawdict(line))
    assert extracted == "الحد 28 يوما"


def test_inverted_rtl_paragraph_lines_are_reordered_only_when_visual_ltr_detected() -> None:
    """Inverted RTL paragraphs flip top-to-bottom; normal RTL paragraphs stay untouched."""
    inverted = [
        ("نهاية الفقرة في السطر الأول.", (60.0, 80.0, 520.0, 96.0), True, True),
        ("السطر الأوسط من الفقرة الطويلة", (70.0, 100.0, 520.0, 116.0), True, False),
        ("بداية الفقرة", (380.0, 120.0, 520.0, 136.0), True, True),
    ]
    assert _maybe_fix_inverted_rtl_paragraphs(inverted) == [
        "بداية الفقرة",
        "السطر الأوسط من الفقرة الطويلة",
        "نهاية الفقرة في السطر الأول.",
    ]

    # When no visual-LTR run reordering occurred on the page, normal paragraphs never flip.
    normal = [
        ("السطر الأول ينتهي بنقطة.", (60.0, 80.0, 520.0, 96.0), True, False),
        ("سطر ثان قصير", (380.0, 100.0, 520.0, 116.0), True, False),
    ]
    assert _maybe_fix_inverted_rtl_paragraphs(normal) == [
        "السطر الأول ينتهي بنقطة.",
        "سطر ثان قصير",
    ]
