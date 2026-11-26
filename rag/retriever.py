"""Retriever component applying similarity threshold and top-k filtering."""
from typing import List, Optional, Tuple

from documents.base import DocumentChunk
from rag.embeddings import EmbeddingEngine
from rag.vector_store import FAISSVectorStore

class Retriever:
    """Retrieves relevant document chunks using vector similarity and threshold filtering."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedding_engine: EmbeddingEngine,
        top_k: int = 4,
        similarity_threshold: float = 0.5,
    ):
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve chunks above similarity threshold, sorted by score descending."""
        k = top_k if top_k is not None else self.top_k
        threshold = similarity_threshold if similarity_threshold is not None else self.similarity_threshold

        query_vec = self.embedding_engine.embed_query(query)
        candidates = self.vector_store.search(query_vec, top_k=k)

        # Apply deterministic threshold filter
        filtered = [(chunk, score) for chunk, score in candidates if score >= threshold]
        return filtered

    def retrieve_chunk_ids(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[str]:
        """Convenience method returning only chunk IDs of retrieved hits."""
        results = self.retrieve(query, top_k=top_k, similarity_threshold=similarity_threshold)
        return [chunk.chunk_id for chunk, _ in results]

