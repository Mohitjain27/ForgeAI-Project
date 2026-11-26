"""PDF document loader using PyMuPDF."""
from pathlib import Path
import pymupdf as fitz  # PyMuPDF — modern import (fitz alias kept for compatibility)

from documents.base import BaseLoader, LoadedDocument, DocumentLoadError
from utils.logging_setup import logger

class PDFLoader(BaseLoader):
    """Loads PDF documents page by page with corruption checks."""

    def load(self, file_path: Path) -> LoadedDocument:
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        try:
            doc = fitz.open(str(path))
        except Exception as e:
            raise DocumentLoadError(f"Corrupted or invalid PDF '{path.name}': {e}") from e

        try:
            if doc.page_count == 0:
                logger.warning(f"[WARNING] PDF '{path.name}' has 0 pages.")
                return LoadedDocument(filename=path.name, document_type="pdf", pages=[])

            pages: list[tuple[int, str]] = []
            total_text_len = 0

            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                page_text = page.get_text("text").strip()
                page_number = page_index + 1
                if page_text:
                    pages.append((page_number, page_text))
                    total_text_len += len(page_text)

            if total_text_len == 0:
                logger.warning(f"[WARNING] PDF '{path.name}' contains no extractable text.")

            return LoadedDocument(
                filename=path.name,
                document_type="pdf",
                pages=pages,
            )
        finally:
            doc.close()

