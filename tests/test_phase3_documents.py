"""Unit tests for Phase 3 document parsing and chunking."""

from io import BytesIO
import unittest

from docx import Document as DocxDocument

from backend.services.chunker import chunk_parsed_document
from backend.services.document_parser import DocumentParseError, parse_document_bytes


class TestDocumentParser(unittest.TestCase):
    """Tests for TXT and DOCX parsing and validation."""

    def test_parse_txt_document(self) -> None:
        raw = b"Line one of enterprise policy.\n\nLine two with details."
        parsed = parse_document_bytes("policy.txt", raw)
        self.assertEqual(parsed.file_type, "txt")
        self.assertEqual(parsed.page_count, 1)
        self.assertEqual(len(parsed.sections), 1)
        self.assertIn("enterprise policy", parsed.sections[0].text)

    def test_parse_docx_document(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("Quarterly Revenue Report")
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Region"
        table.rows[0].cells[1].text = "EMEA"
        buf = BytesIO()
        doc.save(buf)

        parsed = parse_document_bytes("report.docx", buf.getvalue())
        self.assertEqual(parsed.file_type, "docx")
        self.assertIn("Quarterly Revenue Report", parsed.sections[0].text)
        self.assertIn("Region | EMEA", parsed.sections[0].text)

    def test_unsupported_extension_raises(self) -> None:
        with self.assertRaises(DocumentParseError):
            parse_document_bytes("image.png", b"1234")

    def test_empty_file_raises(self) -> None:
        with self.assertRaises(DocumentParseError):
            parse_document_bytes("empty.txt", b"")


class TestChunker(unittest.TestCase):
    """Tests for overlapping text chunking and metadata preservation."""

    def test_chunk_parsed_document_preserves_metadata(self) -> None:
        long_text = "\n\n".join(
            [f"Paragraph {i}: Enterprise RAG systems ground answers in source documents." for i in range(25)]
        )
        parsed = parse_document_bytes("guide.txt", long_text.encode("utf-8"))
        chunks = chunk_parsed_document(parsed, chunk_size=300, chunk_overlap=50)

        self.assertGreater(len(chunks), 1)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        for chunk in chunks:
            self.assertEqual(chunk.page_number, 1)
            self.assertEqual(chunk.metadata["filename"], "guide.txt")
            self.assertGreater(chunk.token_count, 0)

    def test_invalid_overlap_raises(self) -> None:
        parsed = parse_document_bytes("small.txt", b"Hello world")
        with self.assertRaises(ValueError):
            chunk_parsed_document(parsed, chunk_size=200, chunk_overlap=200)


if __name__ == "__main__":
    unittest.main()
