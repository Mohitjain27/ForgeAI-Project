"""DOCX document loader using python-docx."""
from pathlib import Path
import docx

from documents.base import BaseLoader, LoadedDocument, DocumentLoadError
from utils.logging_setup import logger

class DocxLoader(BaseLoader):
    """Loads Word DOCX documents, extracting text paragraphs and tables."""

    def load(self, file_path: Path) -> LoadedDocument:
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        try:
            doc = docx.Document(str(path))
        except Exception as e:
            raise DocumentLoadError(f"Corrupted or invalid DOCX '{path.name}': {e}") from e

        paragraphs_text: list[str] = []

        # Extract text from paragraphs
        for p in doc.paragraphs:
            txt = p.text.strip()
            if txt:
                paragraphs_text.append(txt)

        # Extract text from tables
        for table in doc.tables:
            table_lines: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                paragraphs_text.append("\n".join(table_lines))

        full_text = "\n\n".join(paragraphs_text).strip()
        if not full_text:
            logger.warning(f"[WARNING] DOCX '{path.name}' contains no text.")
            return LoadedDocument(filename=path.name, document_type="docx", pages=[])

        # DOCX lacks native fixed pages without rendering engine; treat as page 1
        return LoadedDocument(
            filename=path.name,
            document_type="docx",
            pages=[(1, full_text)],
        )

