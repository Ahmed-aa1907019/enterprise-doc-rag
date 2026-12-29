"""Unit tests for Arabic/English text normalization and language detection."""

from __future__ import annotations

from rag_assistant.ingestion.normalizer import (
    detect_language,
    normalize_display_text,
    normalize_search_text,
    unmapped_glyph_stats,
)


def test_normalize_display_text_cleans_presentation_forms_and_whitespace() -> None:
    """NFKC should convert Arabic presentation forms and tidy irregular PDF spacing."""
    # "\uFE8D\uFEDF\uFECC\uFEAE\uFE91\uFEF4\uFE94" is Arabic Presentation Forms for "العربية"
    raw = (
        "  \u200f\ufe8d\ufedf\ufecc\ufeae\ufe91\ufef4\ufe94   و   English\r\n\r\n\r\nParagraph 2  "
    )
    cleaned = normalize_display_text(raw)

    assert cleaned == "العربية و English\n\nParagraph 2"
    assert "\u200f" not in cleaned
    assert normalize_display_text("multi\u00adfactor\nwrap\u00ad\nped") == "multi-factor\nwrapped"


def test_normalize_search_text_strips_tashkeel_tatweel_and_normalizes_alef_and_digits() -> None:
    """Search normalization should make diacritized Arabic and Arabic-Indic numerals uniform."""
    raw = "المَادَّةُ ١٥: إِجَازَةُ الـــمُوَظَّفِ أَوْ آلِيَّةُ العَمَلِ عَلَى المَشْرُوعِ"
    normalized = normalize_search_text(raw)

    assert "15" in normalized
    assert "١٥" not in normalized
    assert "ـ" not in normalized
    assert normalized == "المادة 15: اجازة الموظف او الية العمل علي المشروع"


def test_display_text_preserves_diacritics_while_search_text_strips_them() -> None:
    """Display text stays readable while search text normalizes orthographic variants."""
    raw = "الإِجَازَةُ السَّنَوِيَّةُ"
    assert normalize_display_text(raw) == raw
    assert normalize_search_text(raw) == "الاجازة السنوية"


def test_detect_language_handles_ar_en_mixed_and_unknown() -> None:
    """Language detector should classify Arabic, English, mixed, and numeric-only strings."""
    assert detect_language("ما هي سياسة العمل عن بعد للموظفين؟") == "ar"
    assert detect_language("What is the annual leave policy for employees?") == "en"
    assert detect_language("سياسة SLA لخدمات Cloud API للمؤسسات") == "mixed"
    assert detect_language("12345 — 2026") == "unknown"
    assert detect_language("   ") == "unknown"


def test_normalize_repairs_arabic_shadda_ligature_spaces_and_latin_ligatures() -> None:
    """NFKC shadda presentation forms must not split Arabic words; Latin/Arabic ligatures expand."""
    # "\uFC60" is Arabic Ligature Shadda with Fatha (emitted by Arial/Tahoma PDFs);
    # raw NFKC expands it to " \u064E\u0651", which previously broke "المَادَّةُ" into "المَاد َّةُ".
    raw = "المَاد\ufc60ةُ الس\ufc60نَوِي\ufc60ةُ \ufefb \ufb01le \ufb02ow \u061c"
    display = normalize_display_text(raw)
    search = normalize_search_text(raw)

    assert "المَادَّةُ" in display
    assert "السَّنَوِيَّةُ" in display
    assert "الماد ة" not in search
    assert "الس نوي ة" not in search
    assert search == "المادة السنوية لا file flow"
    assert "\u061c" not in display


def test_normalize_search_folds_farsi_kaf_and_yeh_variants() -> None:
    """Farsi/Urdu Kaf and Yeh glyphs from cross-platform fonts should match standard Arabic."""
    assert normalize_search_text("کتاب فارسی") == "كتاب فارسي"


def test_unmapped_glyph_stats_and_cleanup_for_broken_tounicode_maps() -> None:
    """Replacement chars (U+FFFD) and PUA glyphs (U+E000-U+F8FF) are measured and stripped."""
    garbled = "\ufffd\ufffd\ufffd\ue001\uf0b7 ok"
    count, ratio = unmapped_glyph_stats(garbled)

    assert count == 5
    assert ratio > 0.70
    assert normalize_display_text(garbled) == "ok"
    assert unmapped_glyph_stats("clean text") == (0, 0.0)


def test_normalize_reattaches_word_final_diacritic_without_gluing_next_word() -> None:
    """Literal PDF spaces emitted before a word-final diacritic must stay as word boundaries."""
    raw = "ذائع \u064eالصِّيت ومثالاً \u064bلكُتَّاب وحفاوة \u064bمن قِبل النقاد"
    display = normalize_display_text(raw)

    assert "ذائعَ الصِّيت" in display
    assert "حفاوةً من" in display
    assert "ذائعَالصِّيت" not in display
    assert "حفاوةًمن" not in display
