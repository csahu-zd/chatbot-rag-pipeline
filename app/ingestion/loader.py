"""Load common learning-material formats; optional parsers fail with clear messages."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import unicodedata


def clean_pdf_text(text: str) -> str:
    """Normalize extracted PDF layout text before chunking."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n+", text):
        lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in block.splitlines()]
        lines = [line for line in lines if line]
        if lines:
            paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs).strip()


def validate_extracted_text(text: str, min_characters: int = 20) -> None:
    meaningful = re.sub(r"\s+", "", text)
    if len(meaningful) < min_characters:
        raise ValueError(
            f"Extracted text is too short; require at least {min_characters} non-whitespace characters"
        )
    readable = sum(character.isalnum() or character.isspace() for character in text)
    if text and readable / len(text) < 0.5:
        raise ValueError("Extracted text contains too few readable characters")


def extract_text(
    filename: str,
    content: bytes,
    progress_callback: Callable[[dict], None] | None = None,
) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        text = content.decode("utf-8-sig", errors="replace")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
            from io import BytesIO
        except ImportError as exc:
            raise ValueError("PDF support requires the optional pypdf dependency") from exc
        pages = PdfReader(BytesIO(content)).pages
        extracted_pages = []
        for page_number, page in enumerate(pages, start=1):
            extracted_pages.append(page.extract_text() or "")
            if progress_callback:
                progress_callback(
                    {
                        "pages_processed": page_number,
                        "pages_total": len(pages),
                        "message": f"Extracted text from {page_number} of {len(pages)} PDF pages",
                    }
                )
        text = "\n".join(extracted_pages)
    elif suffix == ".docx":
        try:
            from docx import Document
            from io import BytesIO
        except ImportError as exc:
            raise ValueError("DOCX support requires the optional python-docx dependency") from exc
        text = "\n".join(paragraph.text for paragraph in Document(BytesIO(content)).paragraphs)
    else:
        raise ValueError("Supported formats: PDF, TXT, Markdown, DOCX")
    if suffix == ".pdf":
        text = clean_pdf_text(text)
    return re.sub(r"[\t\r\f\v ]+", " ", text).strip()
