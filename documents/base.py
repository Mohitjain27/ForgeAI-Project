"""Base interfaces and data structures for document loading."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from pydantic import BaseModel, Field

class DocumentChunk(BaseModel):
    document: str
    page: int
    chunk_id: str
    text: str
    document_type: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class LoadedDocument(BaseModel):
    filename: str
    document_type: str
    pages: List[tuple[int, str]]  # list of (page_num, text)
    raw_dataframe: Optional[Any] = None  # retained for CSV lookup

    model_config = {"arbitrary_types_allowed": True}

class DocumentLoadError(Exception):
    """Raised when a document cannot be parsed or loaded."""
    pass

class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when encountering an unsupported file extension."""
    pass

class BaseLoader(ABC):
    """Abstract base class for document type loaders."""

    @abstractmethod
    def load(self, file_path: Path) -> LoadedDocument:
        """Load and parse file into a LoadedDocument."""
        pass

