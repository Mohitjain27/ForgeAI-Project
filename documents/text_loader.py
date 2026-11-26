"""Plain text and Markdown document loader."""
from pathlib import Path

from documents.base import BaseLoader, LoadedDocument, DocumentLoadError
from utils.logging_setup import logger

class TextLoader(BaseLoader):
    """Loads plain text (.txt) and Markdown (.md) documents."""

    def load(self, file_path: Path) -> LoadedDocument:
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        text = ""
        # Try UTF-8 first, fallback to latin-1
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            try:
                with open(path, "r", encoding="latin-1") as f:
                    text = f.read()
            except Exception as e:
                raise DocumentLoadError(f"Failed to decode text file '{path.name}': {e}") from e

        text = text.strip()
        if not text:
            logger.warning(f"[WARNING] Text file '{path.name}' is empty.")
            return LoadedDocument(filename=path.name, document_type="text", pages=[])

        return LoadedDocument(
            filename=path.name,
            document_type="text",
            pages=[(1, text)],
        )

