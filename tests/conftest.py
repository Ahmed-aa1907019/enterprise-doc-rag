"""Shared pytest fixtures, including OS-independent Arabic & English PDF builders."""

from __future__ import annotations

from collections.abc import Callable

import pymupdf
import pytest

_HELVETICA_FONT_BUFFER = pymupdf.Font("helv").buffer


def build_pdf_bytes(pages: list[str]) -> bytes:
    """Generate a real multi-page PDF in memory containing the supplied page texts.

    Uses ISO 32000-1 `/Span <</ActualText <FEFF...>>> BDC ... EMC` marked-content
    spans (UTF-16BE with BOM) over PyMuPDF's built-in Base-14 Helvetica font so
    Arabic (including diacritics, ligatures, and Arabic-Indic digits) and English
    text extract identically in logical order on Windows, macOS, and minimal Linux
    CI runners without depending on host system fonts.
    """
    doc = pymupdf.open()

    try:
        for text in pages:
            page = doc.new_page(width=595, height=842)  # A4
            if not text:
                continue

            page.insert_font(fontname="F1", fontbuffer=_HELVETICA_FONT_BUFFER)
            stream_parts: list[str] = ["BT", "/F1 11 Tf", "50 780 Td", "16 TL"]

            for idx, line in enumerate(text.splitlines()):
                if idx > 0:
                    stream_parts.append("T*")
                if not line:
                    continue
                utf16_hex = (b"\xfe\xff" + line.encode("utf-16-be")).hex().upper()
                stream_parts.append(f"/Span <</ActualText <{utf16_hex}>>> BDC")
                stream_parts.append("( ) Tj")
                stream_parts.append("EMC")

            stream_parts.append("ET")

            content_xref = doc.get_new_xref()
            doc.update_object(content_xref, "<<>>")
            doc.update_stream(content_xref, "\n".join(stream_parts).encode("ascii"))
            page.set_contents(content_xref)

        return doc.tobytes()
    finally:
        doc.close()


@pytest.fixture
def pdf_factory() -> Callable[[list[str]], bytes]:
    """Return a helper that builds multi-page PDF bytes from a list of page strings."""
    return build_pdf_bytes
