"""Character-based chunking strategies with explicit overlap."""

from __future__ import annotations

import re
from collections.abc import Iterator


def _iter_fixed_chunks_range(
    text: str, start: int, end: int, size: int, overlap: int
) -> Iterator[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    stride = size - overlap
    buffer = ""
    started = False
    pending_space = False
    emitted_chunk = False

    for offset in range(start, end, 64 * 1024):
        block = text[offset : min(offset + 64 * 1024, end)]
        collapsed = re.sub(r"\s+", " ", block)
        body = collapsed.strip(" ")
        if not body:
            pending_space = started
            continue
        if started and (pending_space or collapsed.startswith(" ")):
            buffer += " "
        buffer += body
        started = True
        pending_space = collapsed.endswith(" ")
        while len(buffer) >= size:
            yield buffer[:size]
            buffer = buffer[stride:]
            emitted_chunk = True

    if buffer and (not emitted_chunk or len(buffer) > overlap):
        yield buffer


def iter_fixed_chunks(text: str, size: int = 700, overlap: int = 100) -> Iterator[str]:
    yield from _iter_fixed_chunks_range(text, 0, len(text), size, overlap)


def fixed_chunks(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    return list(iter_fixed_chunks(text, size, overlap))


def iter_paragraph_chunks(text: str, size: int = 700) -> Iterator[str]:
    """Pack paragraphs together; split an oversized paragraph at character boundaries."""
    if size <= 0:
        raise ValueError("Require size > 0")

    current = ""
    start = 0
    for boundary in re.finditer(r"\n\s*\n", text):
        paragraph_start = start
        paragraph_end = boundary.start()
        start = boundary.end()
        while paragraph_start < paragraph_end and text[paragraph_start].isspace():
            paragraph_start += 1
        while paragraph_end > paragraph_start and text[paragraph_end - 1].isspace():
            paragraph_end -= 1
        if paragraph_start == paragraph_end:
            continue
        if paragraph_end - paragraph_start > size:
            if current:
                yield current
                current = ""
            yield from _iter_fixed_chunks_range(
                text, paragraph_start, paragraph_end, size, 0
            )
            continue
        paragraph = text[paragraph_start:paragraph_end]
        if not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= size:
            current += "\n\n" + paragraph
        else:
            yield current
            current = paragraph

    paragraph_start = start
    paragraph_end = len(text)
    while paragraph_start < paragraph_end and text[paragraph_start].isspace():
        paragraph_start += 1
    while paragraph_end > paragraph_start and text[paragraph_end - 1].isspace():
        paragraph_end -= 1
    if paragraph_start < paragraph_end:
        if paragraph_end - paragraph_start > size:
            if current:
                yield current
            yield from _iter_fixed_chunks_range(
                text, paragraph_start, paragraph_end, size, 0
            )
            current = ""
        else:
            paragraph = text[paragraph_start:paragraph_end]
            if not current:
                current = paragraph
            elif len(current) + len(paragraph) + 2 <= size:
                current += "\n\n" + paragraph
            else:
                yield current
                current = paragraph
    if current:
        yield current


def paragraph_chunks(text: str, size: int = 700) -> list[str]:
    return list(iter_paragraph_chunks(text, size))
