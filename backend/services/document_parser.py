"""Document text extraction for PDF, DOCX, and TXT files."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class ParsedSection:
    """Extracted text segment preserving page/section location for citations."""

    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Structured extraction output for an uploaded file."""

    filename: str
    file_type: str
    page_count: int
    sections: list[ParsedSection]


class DocumentParseError(ValueError):
    """Raised when an uploaded document cannot be parsed or contains no text."""


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes before chunking."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def _parse_pdf(filename: str, content: bytes) -> ParsedDocument:
    """Extract text page-by-page from a PDF byte stream."""
    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Unable to read PDF '{filename}': {exc}") from exc

    sections: list[ParsedSection] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            sections.append(
                ParsedSection(
                    text=cleaned,
                    page_number=page_idx,
                    section_title=f"Page {page_idx}",
                )
            )

    if not sections:
        raise DocumentParseError(
            f"No extractable text found in PDF '{filename}'. "
            "Scanned or image-only PDFs require OCR before indexing."
        )

    return ParsedDocument(
        filename=filename,
        file_type="pdf",
        page_count=len(reader.pages),
        sections=sections,
    )


def _parse_docx(filename: str, content: bytes) -> ParsedDocument:
    """Extract paragraphs and tables from a DOCX byte stream."""
    try:
        doc = DocxDocument(BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Unable to read DOCX '{filename}': {exc}") from exc

    blocks: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    combined = _clean_text("\n\n".join(blocks))
    if not combined:
        raise DocumentParseError(f"DOCX '{filename}' contains no extractable text.")

    return ParsedDocument(
        filename=filename,
        file_type="docx",
        page_count=1,
        sections=[ParsedSection(text=combined, page_number=1, section_title="Document Body")],
    )


def _parse_txt(filename: str, content: bytes) -> ParsedDocument:
    """Decode plain text bytes with UTF-8/Latin-1 fallback."""
    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentParseError(f"Unable to decode text file '{filename}'.")

    cleaned = _clean_text(decoded)
    if not cleaned:
        raise DocumentParseError(f"Text file '{filename}' is empty.")

    return ParsedDocument(
        filename=filename,
        file_type="txt",
        page_count=1,
        sections=[ParsedSection(text=cleaned, page_number=1, section_title="Plain Text")],
    )


def parse_document_bytes(filename: str, content: bytes) -> ParsedDocument:
    """Parse PDF, DOCX, or TXT bytes into structured sections."""
    if not content:
        raise DocumentParseError(f"Uploaded file '{filename}' is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentParseError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported types: {allowed}"
        )

    if suffix == ".pdf":
        return _parse_pdf(filename, content)
    if suffix == ".docx":
        return _parse_docx(filename, content)
    return _parse_txt(filename, content)
