"""Document dispatcher and folder loading entry point."""
from pathlib import Path
from typing import Dict, List, Type

from documents.base import (
    BaseLoader,
    LoadedDocument,
    DocumentLoadError,
    UnsupportedFileTypeError,
)
from documents.pdf_loader import PDFLoader
from documents.docx_loader import DocxLoader
from documents.csv_loader import CSVLoader
from documents.text_loader import TextLoader
from utils.logging_setup import logger

LOADER_MAPPING: Dict[str, Type[BaseLoader]] = {
    ".pdf": PDFLoader,
    ".docx": DocxLoader,
    ".csv": CSVLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}

def get_loader(file_path: Path) -> BaseLoader:
    ext = file_path.suffix.lower()
    loader_cls = LOADER_MAPPING.get(ext)
    if not loader_cls:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext}' for file '{file_path.name}'. "
            f"Supported extensions: {list(LOADER_MAPPING.keys())}"
        )
    return loader_cls()

def load_document(file_path: Path) -> LoadedDocument:
    loader = get_loader(file_path)
    return loader.load(file_path)

def load_directory(folder_path: Path) -> List[LoadedDocument]:
    """
    Load all supported documents from a directory.
    Handles empty folders, skips unsupported types with warnings,
    and returns loaded documents.
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise DocumentLoadError(f"Directory not found or not a directory: {folder}")

    files = sorted([p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")])
    if not files:
        logger.warning(f"[WARNING] Folder '{folder}' is empty or contains no valid files.")
        return []

    loaded_docs: List[LoadedDocument] = []
    for f in files:
        ext = f.suffix.lower()
        if ext not in LOADER_MAPPING:
            logger.warning(f"[WARNING] Skipping unsupported file type '{ext}': {f.name}")
            continue

        try:
            doc = load_document(f)
            loaded_docs.append(doc)
        except DocumentLoadError as e:
            logger.error(f"[ERROR] Could not load document '{f.name}': {e}")
            raise

    logger.info(f"[INFO] Loaded {len(loaded_docs)} documents from '{folder.name}'")
    return loaded_docs

