"""CSV document loader using pandas."""
from pathlib import Path
import pandas as pd

from documents.base import BaseLoader, LoadedDocument, DocumentLoadError
from utils.logging_setup import logger

class CSVLoader(BaseLoader):
    """Loads CSV files, retaining the DataFrame AND serializing rows into textual chunks."""

    def load(self, file_path: Path) -> LoadedDocument:
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        try:
            df = pd.read_csv(path)
        except Exception as e:
            raise DocumentLoadError(f"Corrupted or unreadable CSV '{path.name}': {e}") from e

        if df.empty:
            logger.warning(f"[WARNING] CSV '{path.name}' is empty.")
            return LoadedDocument(filename=path.name, document_type="csv", pages=[], raw_dataframe=df)

        # Group rows into readable textual representation for RAG indexing
        row_descriptions: list[str] = []
        for idx, row in df.iterrows():
            row_dict = row.dropna().to_dict()
            items_str = ", ".join(f"{col}: {val}" for col, val in row_dict.items())
            row_descriptions.append(f"Row {idx + 1}: {items_str}")

        text_content = f"CSV File: {path.name}\nColumns: {', '.join(df.columns)}\nTotal Rows: {len(df)}\n\n" + "\n".join(row_descriptions)

        return LoadedDocument(
            filename=path.name,
            document_type="csv",
            pages=[(1, text_content)],
            raw_dataframe=df,
        )

