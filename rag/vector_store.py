"""FAISS vector store with sidecar JSON chunk metadata.

Render/memory safety:
  - ``import faiss`` and ``import numpy`` are deferred to first use so the
    FAISS shared library (~30 MB) is not mapped into the process at import time.
"""
import json
from pathlib import Path
from typing import List, Tuple

from documents.base import DocumentChunk
from utils.logging_setup import logger


def _faiss():
    """Return the faiss module, importing it lazily on first call."""
    import faiss as _f  # noqa: PLC0415
    return _f


def _np():
    """Return numpy, importing it lazily on first call."""
    import numpy as _n  # noqa: PLC0415
    return _n


class FAISSVectorStore:
    """FAISS vector index using Inner Product (cosine similarity on normalized vectors)."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = _faiss().IndexFlatIP(dimension)
        self.chunks: List[DocumentChunk] = []

    def add(self, chunks: List[DocumentChunk], embeddings) -> None:
        """Add chunks and their normalized embeddings to the index."""
        np = _np()
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk count ({len(chunks)}) does not match embeddings count ({len(embeddings)})")

        if len(chunks) == 0:
            return

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k: int = 4) -> List[Tuple[DocumentChunk, float]]:
        """Search top-k most similar chunks. Returns (chunk, score) pairs."""
        np = _np()
        if self.index.ntotal == 0:
            return []

        if query_embedding.ndim == 1:
            query_embedding = np.expand_dims(query_embedding, axis=0)

        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)

        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_embedding, actual_k)

        results: List[Tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def save(self, directory: Path) -> None:
        """Save FAISS index and chunk metadata sidecar JSON to directory."""
        faiss = _faiss()
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        index_file = dir_path / "index.faiss"
        faiss.write_index(self.index, str(index_file))

        metadata_file = dir_path / "chunks.json"
        serialized = [c.model_dump() for c in self.chunks]
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2)

        logger.info(f"[INFO] Saved FAISS index ({self.index.ntotal} vectors) to {dir_path}")

    @classmethod
    def load(cls, directory: Path) -> "FAISSVectorStore":
        """Load FAISS index and chunk metadata sidecar JSON from directory."""
        faiss = _faiss()
        dir_path = Path(directory)
        index_file = dir_path / "index.faiss"
        metadata_file = dir_path / "chunks.json"

        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(f"Missing index or metadata in {dir_path}")

        index = faiss.read_index(str(index_file))
        with open(metadata_file, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)

        store = cls(dimension=index.d)
        store.index = index
        store.chunks = [DocumentChunk.model_validate(c) for c in raw_chunks]
        return store
