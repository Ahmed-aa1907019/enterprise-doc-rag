"""Arabic and English text normalization and lightweight script-based language detection."""

from __future__ import annotations

import re
import unicodedata

from rag_assistant.schemas.documents import LanguageCode

# Invisible Unicode formatting/directional control characters frequently embedded in Arabic PDFs
# (including U+061C Arabic Letter Mark, zero-width spaces/joiners, and bidi override/isolate marks).
_ZERO_WIDTH_AND_BIDI_RE = re.compile(r"[\u061C\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")

# Non-printable ASCII/Unicode control characters except tab (\t) and newline (\n).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")

# Unmapped/corrupted glyphs produced by PDFs with broken or missing ToUnicode font maps
# (Unicode replacement character U+FFFD and Private Use Area U+E000-U+F8FF).
_UNMAPPED_GLYPH_RE = re.compile(r"[\uFFFD\uE000-\uF8FF]")

# Spacing Arabic presentation-form diacritics (U+FC5E-U+FC63 shadda ligatures and
# U+FE70-U+FE7F spacing harakat) decompose under NFKC into an ASCII space + combining
# marks, which would split Arabic words mid-word (e.g. "المَادﱠةُ" -> "المَاد َّةُ").
# Map them directly to their combining marks before NFKC so no spurious space is injected.
_SPACING_ARABIC_DIACRITIC_MAP = str.maketrans(
    {
        chr(cp): dec[1:]
        for cp in (*range(0xFC5E, 0xFC64), *range(0xFE70, 0xFE80))
        if (dec := unicodedata.normalize("NFKC", chr(cp))).startswith(" ") and len(dec) > 1
    }
)

# Some Arabic PDF typesetters (e.g. InDesign/Linotype) emit a literal space *before* a
# word-final combining diacritic ("ذائع َالصِّيت"). Move the combining mark(s) back onto
# the preceding Arabic letter while preserving the inter-word space after the diacritic.
_SPACE_BEFORE_COMBINING_ARABIC_RE = re.compile(
    r"(?<=[\u0621-\u064A\u066E-\u06D3]) +([\u064B-\u065F\u0670]+)"
)

# Arabic diacritics (tashkeel / harakat) and Quranic annotation marks.
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

# Tatweel / Kashida elongation character (e.g., "الـــعربية" -> "العربية").
_TATWEEL = "\u0640"

# Unify Alef/Yaa/Kaf variants (including Farsi/Urdu Kaf & Yeh from cross-platform PDF fonts)
# and Arabic-Indic digits for consistent search and embedding.
_SEARCH_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ی": "ي",
        "ک": "ك",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u0750-\u077F\u08A0-\u08FF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def unmapped_glyph_stats(text: str) -> tuple[int, float]:
    """Return `(unmapped_count, unmapped_ratio)` for replacement/PUA glyphs in raw PDF text.

    PDFs with broken or missing `ToUnicode` font maps emit `U+FFFD` replacement characters
    or Private Use Area (`U+E000-U+F8FF`) codepoints. Measuring their share of non-whitespace
    characters before cleanup allows the parser to detect corrupted text layers and invoke OCR.
    """
    if not text:
        return 0, 0.0

    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return 0, 0.0

    unmapped = len(_UNMAPPED_GLYPH_RE.findall(text))
    return unmapped, unmapped / non_ws


def normalize_display_text(text: str) -> str:
    """Clean raw PDF text for human-readable display and LLM context.

    Applies Unicode NFKC normalization (which converts Arabic Presentation Forms
    and PDF ligatures back into standard characters), repairs spaces introduced
    by NFKC decomposition of Arabic shadda/diacritic presentation ligatures,
    removes stray directional control markers and unmapped replacement/PUA
    glyphs, and tidies irregular PDF whitespace while preserving paragraph
    breaks and natural Arabic orthography.
    """
    if not text:
        return ""

    cleaned = text.translate(_SPACING_ARABIC_DIACRITIC_MAP)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin line-wrapped soft hyphens and convert inline soft hyphens to standard '-'.
    cleaned = cleaned.replace("\u00ad\n", "").replace("\u00ad", "-")
    cleaned = _ZERO_WIDTH_AND_BIDI_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _UNMAPPED_GLYPH_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_COMBINING_ARABIC_RE.sub(r"\1 ", cleaned)

    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_search_text(text: str) -> str:
    """Normalize text further for semantic embedding and retrieval consistency.

    In addition to `normalize_display_text`, removes Arabic diacritics (tashkeel),
    tatweel elongation characters, unifies Alef/Alef-Maksura forms, and converts
    Arabic-Indic numerals (٠-٩) to Western digits (0-9) so cross-lingual queries
    like 'Article 15' match 'المادة ١٥'.
    """
    cleaned = normalize_display_text(text)
    if not cleaned:
        return ""

    cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.replace(_TATWEEL, "")
    cleaned = cleaned.translate(_SEARCH_CHAR_MAP)
    cleaned = _HORIZONTAL_WS_RE.sub(" ", cleaned)
    return cleaned.strip()


def detect_language(text: str) -> LanguageCode:
    """Classify text language as `'ar'`, `'en'`, `'mixed'`, or `'unknown'`.

    Uses Unicode script ratios (Arabic vs. Latin letters), making it instant,
    offline, deterministic, and reliable even on very short queries.
    """
    normalized = normalize_display_text(text)
    if not normalized:
        return "unknown"

    arabic_count = len(_ARABIC_LETTER_RE.findall(normalized))
    latin_count = len(_LATIN_LETTER_RE.findall(normalized))
    total = arabic_count + latin_count

    if total == 0:
        return "unknown"

    arabic_ratio = arabic_count / total
    latin_ratio = latin_count / total

    if arabic_ratio >= 0.70:
        return "ar"
    if latin_ratio >= 0.70:
        return "en"
    return "mixed"
