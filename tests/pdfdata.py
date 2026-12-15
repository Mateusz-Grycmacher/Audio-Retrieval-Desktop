"""Tiny generated PDFs for script tests (LLD §6.2, §10.2).

Built in the test with `pypdfium2` (already a runtime dependency, ADR-0006): every line is
one text object in the standard Helvetica font. That font has no Polish letters, so the
text must be ASCII (or Latin-1); Polish text is covered by the TXT tests and by the
published synthetic set (tests/integration/test_script_dataset.py). Nothing is committed.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

PAGE_W, PAGE_H = 595, 842  # A4 in points
FONT_SIZE = 10.0
LINE_STEP = 13


def make_pdf(path: Path, pages: Sequence[Sequence[str]]) -> Path:
    """Write a PDF with one page per item; each page shows its lines top-down.

    A page with no lines has no text objects at all (like a scanned page without OCR).
    """
    pdf = pdfium.PdfDocument.new()
    try:
        for lines in pages:
            page = pdf.new_page(PAGE_W, PAGE_H)
            y = PAGE_H - 40
            for line in lines:
                if not line.isascii():
                    raise ValueError(f"standard PDF font cannot show {line!r}")
                obj = pdfium_c.FPDFPageObj_NewTextObj(pdf.raw, b"Helvetica", FONT_SIZE)
                buf = ctypes.create_string_buffer((line + "\0").encode("utf-16-le"))
                pdfium_c.FPDFText_SetText(
                    obj, ctypes.cast(buf, ctypes.POINTER(pdfium_c.FPDF_WCHAR))
                )
                pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 40, y)
                pdfium_c.FPDFPage_InsertObject(page.raw, obj)
                y -= LINE_STEP
            pdfium_c.FPDFPage_GenerateContent(page.raw)
            page.close()
        pdf.save(path)
    finally:
        pdf.close()
    return path


def pdf_page_texts(path: Path) -> list[str]:
    """The text layer per page, as pdfium extracts it (for test preconditions only)."""
    pdf = pdfium.PdfDocument(path)
    try:
        texts = []
        for index in range(len(pdf)):
            page = pdf[index]
            textpage = page.get_textpage()
            texts.append(textpage.get_text_range())
            textpage.close()
            page.close()
        return texts
    finally:
        pdf.close()
