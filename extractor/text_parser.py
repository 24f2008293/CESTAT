"""PDF text extraction using PyMuPDF with optional OCR fallback for scanned orders."""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(slots=True)
class ParsedPDF:
    """Extracted text and metadata from a CESTAT PDF."""

    text: str
    page_count: int
    method: str


def normalize_pdf_text(raw: str) -> str:
    """Clean PDF artifacts, smart quotes, and broken whitespace while preserving paragraphs."""
    if not raw:
        return ""
    replacements = {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2015": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\r\n": "\n",
        "\r": "\n",
    }
    text = raw
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Collapse spaces/tabs within lines without destroying paragraph breaks.
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    cleaned_lines: list[str] = []
    blank_streak = 0
    for ln in lines:
        if not ln:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def _try_ocr_pages(doc: pymupdf.Document) -> tuple[str, str]:
    """Attempt OCR on rendered PDF pages using rapidocr_onnxruntime or pytesseract."""
    # Prefer RapidOCR if installed (pure Python + onnxruntime).
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        import numpy as np
        from PIL import Image

        ocr = RapidOCR()
        chunks: list[str] = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            result, _ = ocr(np.array(img))
            if result:
                chunks.append(" ".join(item[1] for item in result if len(item) > 1))
        text = normalize_pdf_text("\n".join(chunks))
        if text:
            return text, "rapidocr"
    except Exception:
        pass

    # Fallback to Tesseract if binary is installed on PATH.
    if shutil.which("tesseract"):
        try:
            import pytesseract
            from PIL import Image

            chunks = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                chunks.append(pytesseract.image_to_string(img, lang="eng"))
            text = normalize_pdf_text("\n".join(chunks))
            if text:
                return text, "pytesseract"
        except Exception:
            pass

    return "", "ocr_unavailable"


def extract_text_from_pdf(
    source: bytes | str | Path,
    *,
    ocr_min_chars: int = 100,
    enable_ocr: bool = True,
) -> ParsedPDF:
    """Extract clean text from PDF bytes or file path, with OCR fallback for scanned PDFs."""
    if isinstance(source, (str, Path)):
        doc = pymupdf.open(str(source))
    else:
        doc = pymupdf.open(stream=source, filetype="pdf")

    try:
        page_count = len(doc)
        pages_text = [page.get_text("text") for page in doc]
        text = normalize_pdf_text("\n\n".join(pages_text))
        if len(text) >= ocr_min_chars or not enable_ocr or page_count == 0:
            return ParsedPDF(text=text, page_count=page_count, method="pymupdf")

        ocr_text, ocr_method = _try_ocr_pages(doc)
        if len(ocr_text) > len(text):
            return ParsedPDF(text=ocr_text, page_count=page_count, method=ocr_method)
        return ParsedPDF(text=text, page_count=page_count, method=f"pymupdf({ocr_method})")
    finally:
        doc.close()
