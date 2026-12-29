"""Text chunking pipeline preserving source metadata and token counts."""

from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core.config import get_settings
from backend.services.document_parser import ParsedDocument
from backend.services.token_manager import count_tokens


@dataclass(frozen=True)
class TextChunk:
    """Single chunk prepared for embedding and vector persistence."""

    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    token_count: int
    metadata: dict[str, Any]


def chunk_parsed_document(
    parsed_doc: ParsedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split a parsed document's sections into overlapping chunks."""
    cfg = get_settings()
    resolved_size = cfg.chunk_size if chunk_size is None else chunk_size
    resolved_overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap

    if resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[TextChunk] = []
    chunk_idx = 0
    for section in parsed_doc.sections:
        split_texts = splitter.split_text(section.text)
        for text in split_texts:
            stripped = text.strip()
            if not stripped:
                continue
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=section.page_number,
                    section_title=section.section_title,
                    content=stripped,
                    token_count=count_tokens(stripped),
                    metadata={
                        "filename": parsed_doc.filename,
                        "file_type": parsed_doc.file_type,
                        "page_number": section.page_number,
                        "section_title": section.section_title,
                        "chunk_index": chunk_idx,
                    },
                )
            )
            chunk_idx += 1

    return chunks
