"""Character-based chunking strategies with explicit overlap."""

from __future__ import annotations

import re


def fixed_chunks(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    clean = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        chunks.append(clean[start : start + size])
        if start + size >= len(clean):
            break
        start += size - overlap
    return chunks


def paragraph_chunks(text: str, size: int = 700) -> list[str]:
    """Pack paragraphs together; split an oversized paragraph at character boundaries."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(fixed_chunks(paragraph, size, 0))
        elif not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= size:
            current += "\n\n" + paragraph
        else:
            chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks
